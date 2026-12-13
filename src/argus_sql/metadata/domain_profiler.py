"""Offline statistical domain profiler and schema hydrator for Argus-SQL.

Extracts physical column extrema (MIN..MAX) via one batched query per table,
representative distinct sample literals, and grounds CSV semantic descriptions
into cohesive ColumnProfile contracts and hydrated DatabaseSchema instances
inside read-only SQLite sandboxes.
"""

from collections.abc import Sequence
import csv
import logging
import pathlib
import re
import sqlite3

from argus_sql.contracts.types import ColumnSchema
from argus_sql.contracts.types import DatabaseSchema
from argus_sql.contracts.types import TableSchema
from argus_sql.metadata.exceptions import ProfilingError
from argus_sql.metadata.types import ColumnProfile

# Module-level logger following Google Python Style Guide lazy-% conventions.
_LOGGER = logging.getLogger(__name__)

# Numeric SQLite column type prefixes eligible for statistical domain profiling.
# Invariant: floating point and integer types allow min/max arithmetic bounds.
_NUMERIC_PREFIXES: tuple[str, ...] = (
    "INT",
    "REAL",
    "NUM",
    "FLOAT",
    "DOUBLE",
    "DEC",
)

# Temporal column name hints indicating date, timestamp, or temporal periods.
# Invariant: ISO-formatted date strings preserve lexicographical sort order.
_TEMPORAL_NAME_HINTS: frozenset[str] = frozenset({
    "date",
    "datetime",
    "timestamp",
    "time",
    "year",
    "yr",
    "month",
    "ym",
    "yearmonth",
    "period",
    "season",
    "day",
    "dob",
    "birth",
    "birthday",
    "issued",
    "open",
    "closed",
    "created",
    "updated",
})

# Surrogate key and coordinate word tokens excluded from range bounding.
# Invariant: tokenized matching prevents skipping words like 'president' or 'paid'.
_SURROGATE_TOKENS: frozenset[str] = frozenset({
    "id",
    "ids",
    "code",
    "codes",
    "zip",
    "zipcode",
    "phone",
    "tel",
    "fax",
    "ext",
    "lat",
    "lng",
    "lon",
    "latitude",
    "longitude",
    "nces",
    "cds",
    "num",
    "number",
})

# Unambiguously order-preserving ISO date, timestamp, or multi-year span string.
_ISO_DATE_OR_SPAN_RE = re.compile(
    r"^(?:1[89]\d{2}|20\d{2})[-/](?:0[1-9]|1[0-2])[-/](?:0[1-9]|[12]\d|3[01])"
    r"(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?$"
    r"|^(?:19\d{2}|20\d{2})[-/](?:\d{2}|19\d{2}|20\d{2})$"
)

# Compact big-endian `YYYYMM` or `YYYYMMDD` date code (e.g., `'201112'`).
_COMPACT_YM_RE = re.compile(
    r"^(?:19\d{2}|20\d{2})(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])?$"
)

# Zero-padded 24-hour clock time `HH:MM` or `HH:MM:SS` preserving lexical order.
_CLOCK_TIME_RE = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d(?::[0-5]\d(?:\.\d+)?)?$")

# Placeholder strings in metadata CSVs carrying zero semantic signal.
_NOISE_NOTES: frozenset[str] = frozenset({
    "unuseful",
    "not useful",
    "none",
    "n/a",
    "null",
    "commonsense evidence:",
})


def _readonly_sqlite_authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    db_name: str | None,
    source: str | None,
) -> int:
  """Restricts metadata inspection queries strictly to read-only operations.

  Args:
    action: SQLite action code.
    arg1: Action argument 1.
    arg2: Action argument 2.
    db_name: Target database name.
    source: Trigger or view source name.

  Returns:
    sqlite3.SQLITE_OK for read-only actions, sqlite3.SQLITE_DENY otherwise.
  """
  # Authorizer invariant: ignore non-security callback parameters.
  del arg1, arg2, db_name, source
  # Authorizer invariant: allow only read actions and deterministic functions.
  if action in (
      sqlite3.SQLITE_SELECT,
      sqlite3.SQLITE_READ,
      sqlite3.SQLITE_FUNCTION,
  ):
    return sqlite3.SQLITE_OK
  # Security invariant: block all DDL, DML, PRAGMA writes, and attachments.
  return sqlite3.SQLITE_DENY


def _clean_csv_fragment(raw: str) -> str:
  """Collapses multiline CSV text into a compact single-line description string.

  Args:
    raw: Raw text string from a description CSV column.

  Returns:
    Cleaned single-line string with normalized spacing.
  """
  # Cleanliness invariant: replace CR and LF to prevent multi-line DDL injection.
  cleaned = raw.replace("\r", " ").replace("\n", " ")
  # Formatting invariant: replace bullet symbols with semi-colons for readability.
  cleaned = cleaned.replace("·", "; ")
  # Whitespace invariant: collapse repeated whitespace into a single space.
  return re.sub(r"\s+", " ", cleaned).strip(" ;,-")


def _is_surrogate_column(column: ColumnSchema) -> bool:
  """Returns True when `column` is a primary key, surrogate ID, code, or coord.

  Args:
    column: ColumnSchema contract to classify.

  Returns:
    True if range profiling should skip this column as an identifier/coord.
  """
  # Primary keys identify row entities rather than meaningful filter bounds.
  if column.is_primary_key:
    return True
  # Tokenize column identifiers so words like 'paid' or 'president' keep ranges.
  col_low = column.name.lower()
  col_words = set(re.findall(r"[a-z0-9]+", col_low))
  if col_words & _SURROGATE_TOKENS:
    return True
  # Match explicit key suffixes ('cust_id', 'CDSCode') without blocking 'paid'/'valid'.
  return col_low.endswith(("_id", "id", "_code", "code"))


def _format_numeric_bound(val: int | float) -> str:
  """Formats numeric MIN/MAX bounds compactly (up to 4 decimal places).

  Args:
    val: Numeric minimum or maximum scalar value.

  Returns:
    Compact decimal string preserving tiny non-zero ratios.
  """
  # Preserve exact integer bounds without trailing '.0'.
  if isinstance(val, int):
    return str(val)
  rounded = round(val, 4)
  # Retain scientific notation on tiny non-zero rates so bounds never collapse to 0.0.
  if val != 0.0 and rounded == 0.0:
    return f"{val:.2g}"
  return str(rounded)


def _classify_range_bounds(
    col: ColumnSchema,
    raw_min: object,
    raw_max: object,
    is_fk_col: bool = False,
) -> tuple[str, str] | None:
  """Validates `(raw_min, raw_max)` as a genuine temporal or measure range.

  Args:
    col: ColumnSchema contract for affinity and name inspection.
    raw_min: Raw minimum value returned from SQLite.
    raw_max: Raw maximum value returned from SQLite.
    is_fk_col: True when column participates in a foreign-key relationship.

  Returns:
    `(min_str, max_str)` tuple when valid and bounded, else None.
  """
  # Skip empty/all-NULL columns and binary BLOBs or Python booleans.
  if raw_min is None or raw_max is None:
    return None
  if isinstance(raw_min, (bytes, bool)) or isinstance(raw_max, (bytes, bool)):
    return None

  # Collapse whitespace and skip long free-text values (>32 chars).
  dtype = col.data_type.upper()
  c_low = col.name.lower()
  col_words = set(re.findall(r"[a-z0-9]+", c_low))
  min_s = re.sub(r"\s+", " ", str(raw_min)).strip()
  max_s = re.sub(r"\s+", " ", str(raw_max)).strip()
  if not min_s or not max_s or len(min_s) > 32 or len(max_s) > 32:
    return None

  # 1. Temporal ISO dates/timestamps/spans: keep even when min == max.
  if _ISO_DATE_OR_SPAN_RE.fullmatch(min_s) and _ISO_DATE_OR_SPAN_RE.fullmatch(max_s):
    return (min_s, max_s)

  # Detect compact big-endian YYYYMM/YYYYMMDD temporal keys on non-surrogate cols.
  has_temp_hint = (
      dtype in {"DATE", "DATETIME", "TIMESTAMP"}
      or bool(col_words & _TEMPORAL_NAME_HINTS)
      or any(k in c_low for k in ("date", "month", "year", "birth", "issued"))
  )
  is_surr = _is_surrogate_column(col) or is_fk_col
  if (
      has_temp_hint
      and not is_surr
      and _COMPACT_YM_RE.fullmatch(min_s)
      and _COMPACT_YM_RE.fullmatch(max_s)
  ):
    return (min_s, max_s)

  # Preserve zero-padded HH:MM[:SS] clock time spans.
  if (
      (dtype == "TIME" or "time" in col_words or c_low.endswith("time"))
      and _CLOCK_TIME_RE.fullmatch(min_s)
      and _CLOCK_TIME_RE.fullmatch(max_s)
  ):
    return (min_s, max_s)

  # Integer year/season bounds (`1800..2100`).
  if (
      dtype.startswith(_NUMERIC_PREFIXES)
      and bool(col_words & {"year", "yr", "season"})
      and isinstance(raw_min, (int, float))
      and isinstance(raw_max, (int, float))
      and 1800 <= float(raw_min) <= float(raw_max) <= 2100
  ):
    return (str(int(raw_min)), str(int(raw_max)))

  # 2. Numeric measure/flag bounds (`min < max`, excluding PKs/FKs/IDs/coords).
  if not dtype.startswith(_NUMERIC_PREFIXES) or is_surr:
    return None
  # Exclude bank account numbers that lack meaningful ordinal intervals.
  if c_low in {"account", "account_to", "account_from"}:
    return None
  if (
      isinstance(raw_min, (int, float))
      and isinstance(raw_max, (int, float))
      and float(raw_min) < float(raw_max)
  ):
    return (_format_numeric_bound(raw_min), _format_numeric_bound(raw_max))
  return None


class DomainProfiler:
  """Statistical column profiler extracting physical domain bounds and codebooks."""

  def __init__(
      self,
      max_distinct_samples: int = 5,
      sample_scan_limit: int = 1000,
  ) -> None:
    """Initializes the domain profiler with sample and scan thresholds.

    Args:
      max_distinct_samples: Maximum number of sample literals per column.
      sample_scan_limit: Maximum rows scanned when estimating distinctness.
    """
    # Sample cap invariant: prevent prompt bloat while providing grounding context.
    self._max_distinct_samples = max_distinct_samples
    # Scan limit invariant: bound memory and latency during wide table sampling.
    self._sample_scan_limit = sample_scan_limit

  def load_column_descriptions(
      self, description_dir: pathlib.Path | None
  ) -> dict[tuple[str, str], str]:
    """Loads semantic descriptions from database_description CSV files.

    Args:
      description_dir: Directory containing column description CSV files.

    Returns:
      Mapping of (lowercase_table, lowercase_column) to cleaned description.

    Raises:
      ProfilingError: If CSV files cannot be parsed due to format errors.
    """
    # Defensive invariant: return empty dictionary if directory does not exist.
    if description_dir is None or not description_dir.is_dir():
      return {}

    descriptions: dict[tuple[str, str], str] = {}
    # Scan all CSV files in alphabetical order for deterministic behavior.
    for csv_path in sorted(description_dir.glob("*.csv")):
      if csv_path.is_symlink():
        continue
      tbl_fallback = csv_path.stem.lower()
      try:
        # File invariant: read with utf-8-sig to automatically strip BOM tokens.
        with csv_path.open("r", encoding="utf-8-sig", errors="replace") as f:
          reader = csv.DictReader(f)
          for row in reader:
            tbl = (
                row.get("original_table_name")
                or row.get("table_name")
                or tbl_fallback
            ).strip().lower()
            orig_col = _clean_csv_fragment(row.get("original_column_name") or "")
            alias_col = _clean_csv_fragment(row.get("column_name") or "")
            col = (orig_col or alias_col).lower()
            desc = (
                row.get("column_description")
                or row.get("description")
                or ""
            ).strip()
            val_desc = (
                row.get("value_description")
                or row.get("value_notes")
                or ""
            ).strip()

            if not tbl or not col:
              continue

            # Grounding invariant: merge column description with codebook values.
            parts: list[str] = []
            seen_low = {col}
            for frag in (alias_col, desc, val_desc):
              cleaned_frag = _clean_csv_fragment(frag)
              low = cleaned_frag.lower()
              if (
                  cleaned_frag
                  and low not in seen_low
                  and low not in _NOISE_NOTES
              ):
                seen_low.add(low)
                parts.append(cleaned_frag)
            if parts:
              descriptions[(tbl, col)] = " | ".join(parts)[:200]
      except (csv.Error, OSError) as err:
        _LOGGER.warning(
            "Failed reading description CSV %s: %s", csv_path.name, err
        )
        raise ProfilingError(
            f"Failed parsing description CSV {csv_path.name}: {err}"
        ) from err

    return descriptions

  def profile_column(
      self,
      conn: sqlite3.Connection,
      table_name: str,
      column: ColumnSchema,
      description: str = "",
      is_fk_col: bool = False,
  ) -> ColumnProfile:
    """Profiles a single column for min/max extrema, distinctness, and samples.

    Args:
      conn: Active SQLite read-only connection with authorizer attached.
      table_name: Physical table name in SQLite.
      column: ColumnSchema contract describing the attribute.
      description: Optional pre-loaded semantic description.
      is_fk_col: True when column participates in a foreign-key constraint.

    Returns:
      Populated ColumnProfile contract.
    """
    col_name = column.name
    data_type = column.data_type.upper()
    col_low = col_name.lower()
    col_words = set(re.findall(r"[a-z0-9]+", col_low))

    is_numeric = any(data_type.startswith(prefix) for prefix in _NUMERIC_PREFIXES)
    is_temporal = any(hint in col_words for hint in _TEMPORAL_NAME_HINTS) or any(
        k in col_low for k in ("date", "month", "year", "birth", "issued")
    )
    should_range = (
        (is_numeric or is_temporal)
        and not _is_surrogate_column(column)
        and not is_fk_col
    )

    min_val: str | None = None
    max_val: str | None = None
    distinct_count = 0
    null_count = 0
    samples: list[str] = []

    safe_table = table_name.replace('"', '""')
    safe_col = col_name.replace('"', '""')

    try:
      cursor = conn.cursor()
      if should_range:
        # Filter dirty text placeholders ('N/A', '') before computing MIN/MAX.
        val_expr = (
            f'CASE WHEN typeof("{safe_col}") IN (\'integer\', \'real\') THEN "{safe_col}" END'
            if is_numeric
            else f'CASE WHEN typeof("{safe_col}") = \'text\' AND TRIM("{safe_col}") = \'\' THEN NULL ELSE "{safe_col}" END'
        )
        agg_sql = (
            f'SELECT MIN({val_expr}), MAX({val_expr}) FROM "{safe_table}"'
        )
        cursor.execute(agg_sql)
        row = cursor.fetchone()
        if row:
          bounds = _classify_range_bounds(
              column, row[0], row[1], is_fk_col=is_fk_col
          )
          if bounds is not None:
            min_val, max_val = bounds

      # Bound distinct/null sampling to `_sample_scan_limit` rows for O(1) cost.
      stats_sql = (
          f'SELECT COUNT(DISTINCT "{safe_col}"), SUM(CASE WHEN "{safe_col}" IS'
          f' NULL THEN 1 ELSE 0 END) FROM (SELECT "{safe_col}" FROM'
          f' "{safe_table}" LIMIT {self._sample_scan_limit})'
      )
      cursor.execute(stats_sql)
      stat_row = cursor.fetchone()
      if stat_row:
        distinct_count = int(stat_row[0] or 0)
        null_count = int(stat_row[1] or 0)

      # Fetch compact distinct literal samples while skipping large binary blobs.
      sample_sql = (
          f'SELECT DISTINCT "{safe_col}" FROM "{safe_table}" WHERE "{safe_col}"'
          f" IS NOT NULL LIMIT {self._max_distinct_samples}"
      )
      cursor.execute(sample_sql)
      for (val,) in cursor.fetchall():
        if val is not None and not isinstance(val, bytes):
          text = re.sub(r"\s+", " ", str(val)).strip()
          if 1 <= len(text) <= 64:
            samples.append(text)
    except sqlite3.Error as err:
      # Log introspection errors at debug level so partial table metadata survives.
      _LOGGER.debug(
          "Introspection failed on %s.%s: %s", table_name, col_name, err
      )

    # Mark bounded only when distinct or valid min/max bounds were resolved.
    is_bounded = bool(min_val is not None and max_val is not None)
    return ColumnProfile(
        table_name=table_name,
        column_name=col_name,
        data_type=column.data_type,
        min_value=min_val,
        max_value=max_val,
        distinct_count=distinct_count,
        null_count=null_count,
        description=description,
        sample_values=tuple(samples),
        is_bounded=is_bounded,
    )

  def _extract_batched_table_ranges(
      self,
      conn: sqlite3.Connection,
      table: TableSchema,
      fk_columns: frozenset[tuple[str, str]],
  ) -> dict[str, tuple[str, str]]:
    """Extracts all column MIN..MAX bounds for one table in batched queries."""
    # Exclude binary BLOB columns upfront because ordering raw bytes is meaningless.
    cand_cols = [c for c in table.columns if "BLOB" not in c.data_type.upper()]
    if not cand_cols:
      return {}

    t_ident = table.name.replace('"', '""')
    t_low = table.name.lower()
    table_ranges: dict[str, tuple[str, str]] = {}

    # Batch up to 120 columns per SQL query so wide tables avoid N+1 scans.
    for offset in range(0, len(cand_cols), 120):
      chunk = cand_cols[offset : offset + 120]
      proj_exprs: list[str] = []
      for col in chunk:
        c_ident = col.name.replace('"', '""')
        c_words = set(re.findall(r"[a-z0-9]+", col.name.lower()))
        is_num_measure = col.data_type.upper().startswith(
            _NUMERIC_PREFIXES
        ) and not bool(c_words & {"year", "yr", "season"})
        # Filter dirty 'N/A' or blank CSV cells so real extrema are never shadowed.
        if is_num_measure:
          expr = (
              f'CASE WHEN typeof("{c_ident}") IN (\'integer\', \'real\') '
              f'THEN "{c_ident}" END'
          )
        else:
          expr = (
              f'CASE WHEN typeof("{c_ident}") = \'text\' AND '
              f'TRIM("{c_ident}") = \'\' THEN NULL ELSE "{c_ident}" END'
          )
        proj_exprs.append(f"MIN({expr}), MAX({expr})")

      # Execute single-round batched MIN/MAX scan across the column chunk.
      batch_sql = f'SELECT {", ".join(proj_exprs)} FROM "{t_ident}"'
      try:
        row = conn.execute(batch_sql).fetchone()
      except sqlite3.Error as err:
        _LOGGER.debug("Batched range scan skipped on %s: %s", table.name, err)
        continue
      if row is None:
        continue

      # Validate extracted min/max pairs against temporal and measure constraints.
      for idx, col in enumerate(chunk):
        bounds = _classify_range_bounds(
            col,
            row[2 * idx],
            row[2 * idx + 1],
            is_fk_col=((t_low, col.name.lower()) in fk_columns),
        )
        if bounds is not None:
          table_ranges[col.name.lower()] = bounds
    return table_ranges

  def _fetch_column_samples(
      self,
      conn: sqlite3.Connection,
      table_name: str,
      column_name: str,
  ) -> tuple[str, ...]:
    """Fetches up to `max_distinct_samples` short distinct values."""
    # Escape SQLite identifiers safely before issuing bounded sample query.
    t_ident = table_name.replace('"', '""')
    c_ident = column_name.replace('"', '""')
    query = (
        f'SELECT DISTINCT "{c_ident}" FROM "{t_ident}" '
        f'WHERE "{c_ident}" IS NOT NULL LIMIT ?'
    )
    vals: list[str] = []
    try:
      # Cap sample length at 64 chars so prose columns stay compact in prompts.
      for (raw_val,) in conn.execute(query, (self._max_distinct_samples,)):
        if raw_val is None or isinstance(raw_val, bytes):
          continue
        text = re.sub(r"\s+", " ", str(raw_val)).strip()
        if 1 <= len(text) <= 64:
          vals.append(text)
    except sqlite3.Error:
      return ()
    return tuple(vals)

  def profile_database(
      self,
      db_path: pathlib.Path,
      schema: DatabaseSchema,
      description_dir: pathlib.Path | None = None,
      skip_if_hydrated: bool = False,
  ) -> tuple[DatabaseSchema, dict[tuple[str, str], ColumnProfile]]:
    """Profiles all columns in a database using batched queries per table.

    Args:
      db_path: Path to read-only SQLite database file.
      schema: Initial DatabaseSchema contract.
      description_dir: Optional path to directory holding description CSVs.
      skip_if_hydrated: When True and `schema` already carries range or sample
        metadata, builds `ColumnProfile` contracts without re-scanning SQLite.

    Returns:
      Tuple of (hydrated_schema, profile_map) where profile_map maps
      (table_name, column_name) to ColumnProfile.

    Raises:
      ProfilingError: If database cannot be accessed.
    """
    descriptions = self.load_column_descriptions(description_dir)
    fk_columns = frozenset(
        (
            (fk.source_table.lower(), fk.source_column.lower())
            for fk in schema.foreign_keys
        )
    ) | frozenset(
        (
            (fk.target_table.lower(), fk.target_column.lower())
            for fk in schema.foreign_keys
        )
    )

    # Fast-path when `load_bird_split` already hydrated physical value_range bounds.
    has_prehydrated_meta = skip_if_hydrated and any(
        col.value_range is not None
        for tbl in schema.tables
        for col in tbl.columns
    )

    profiles: dict[tuple[str, str], ColumnProfile] = {}
    hydrated_tables: list[TableSchema] = []

    # Reuse existing schema contracts directly when ranges were hydrated at load time.
    if has_prehydrated_meta:
      for table in schema.tables:
        table_low = table.name.lower()
        hydrated_cols: list[ColumnSchema] = []
        # Populate ColumnProfile records from pre-hydrated contracts without DB I/O.
        for col in table.columns:
          desc = descriptions.get((table_low, col.name.lower()), col.description)
          min_v, max_v = col.value_range if col.value_range is not None else (None, None)
          profiles[(table.name, col.name)] = ColumnProfile(
              table_name=table.name,
              column_name=col.name,
              data_type=col.data_type,
              min_value=min_v,
              max_value=max_v,
              distinct_count=len(col.value_examples),
              null_count=0,
              description=desc,
              sample_values=col.value_examples,
              is_bounded=bool(min_v is not None and max_v is not None),
          )
          # Rebuild immutable column schema so newly merged CSV descriptions propagate.
          hydrated_cols.append(
              ColumnSchema(
                  name=col.name,
                  data_type=col.data_type,
                  is_primary_key=col.is_primary_key,
                  description=desc,
                  value_examples=col.value_examples,
                  value_range=col.value_range,
              )
          )
        # Collect table contracts in canonical schema order.
        hydrated_tables.append(
            TableSchema(
                name=table.name,
                columns=tuple(hydrated_cols),
                row_count_hint=table.row_count_hint,
            )
        )
      hydrated_schema = DatabaseSchema(
          db_id=schema.db_id,
          tables=tuple(hydrated_tables),
          foreign_keys=schema.foreign_keys,
      )
      return hydrated_schema, profiles

    # Fail fast before opening SQLite if physical database file is missing.
    if not db_path.is_file():
      raise ProfilingError(f"Database file not found: {db_path}")

    # Enforce RFC 8089 read-only URI mode plus authorizer guard for profiling.
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    try:
      conn = sqlite3.connect(uri, uri=True, timeout=2.0)
      conn.set_authorizer(_readonly_sqlite_authorizer)
      try:
        for table in schema.tables:
          table_low = table.name.lower()
          # Extract MIN..MAX across all table columns in 1 batched scan.
          batched_ranges = self._extract_batched_table_ranges(
              conn, table, fk_columns
          )
          hydrated_columns: list[ColumnSchema] = []

          # Materialize profiles and fallback distinct samples per column.
          for col in table.columns:
            col_low = col.name.lower()
            desc = descriptions.get((table_low, col_low), col.description)
            val_range = batched_ranges.get(col_low) or col.value_range
            samples = col.value_examples or self._fetch_column_samples(
                conn, table.name, col.name
            )
            min_v, max_v = val_range if val_range is not None else (None, None)
            profiles[(table.name, col.name)] = ColumnProfile(
                table_name=table.name,
                column_name=col.name,
                data_type=col.data_type,
                min_value=min_v,
                max_value=max_v,
                distinct_count=len(samples),
                null_count=0,
                description=desc,
                sample_values=samples,
                is_bounded=bool(min_v is not None and max_v is not None),
            )
            # Construct immutable ColumnSchema carrying hydrated metadata.
            hydrated_columns.append(
                ColumnSchema(
                    name=col.name,
                    data_type=col.data_type,
                    is_primary_key=col.is_primary_key,
                    description=desc,
                    value_examples=samples,
                    value_range=val_range,
                )
            )

          hydrated_tables.append(
              TableSchema(
                  name=table.name,
                  columns=tuple(hydrated_columns),
                  row_count_hint=table.row_count_hint,
              )
          )
      finally:
        # Always close read-only SQLite connection even if profiling raises.
        conn.close()
    except sqlite3.Error as err:
      _LOGGER.error("Failed opening database for profiling %s: %s", db_path, err)
      raise ProfilingError(f"Database profiling error for {db_path}: {err}") from err

    hydrated_schema = DatabaseSchema(
        db_id=schema.db_id,
        tables=tuple(hydrated_tables),
        foreign_keys=schema.foreign_keys,
    )
    _LOGGER.info(
        "Successfully profiled database %s: %d tables, %d column profiles.",
        schema.db_id,
        len(hydrated_tables),
        len(profiles),
    )
    return hydrated_schema, profiles
