"""Clean-room Spider 2.0-Lite BigQuery loader and BIRD-to-BigQuery schema mapper.

Loads public Spider 2.0-Lite JSONL splits filtered to Google Cloud BigQuery
instances alongside optional external knowledge documents with strict
`Path.is_relative_to` traversal confinement, and deterministically maps BIRD
`DatabaseSchema` objects onto BigQuery `project.dataset.table` identifiers and
Knowledge Catalog DDL context strings.
"""

from collections.abc import Mapping
import json
import logging
import pathlib
import re

from argus_sql.adapters.exceptions import LLMAdapterAuthError
from argus_sql.adapters.vertex_auth import validate_gcp_project_id
from argus_sql.cloud_gcp.exceptions import CloudGCPError
from argus_sql.cloud_gcp.types import Spider2Task
from argus_sql.contracts.types import DatabaseSchema

# Module-level logger following Google Python Style Guide lazy-% conventions.
_LOGGER = logging.getLogger(__name__)

# Maximum external knowledge document size (1 MiB) guarding against OOM reads.
_MAX_KNOWLEDGE_BYTES: int = 1_048_576

# Strict allow-list for Spider 2.0 instance IDs when mapping to `.sql` files.
# Blocks slashes and traversal segments before synthesizing `<id>.sql` paths.
_SAFE_INSTANCE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

# SQLite declared type affinity to canonical GoogleSQL / BigQuery type map.
# Ensures generated Knowledge Catalog DDL matches BigQuery's native type system.
_SQLITE_TO_BQ_TYPE: dict[str, str] = {
    "INT": "INT64",
    "INTEGER": "INT64",
    "BIGINT": "INT64",
    "SMALLINT": "INT64",
    "TINYINT": "INT64",
    "REAL": "FLOAT64",
    "FLOAT": "FLOAT64",
    "DOUBLE": "FLOAT64",
    "NUMERIC": "NUMERIC",
    "DECIMAL": "NUMERIC",
    "NUMBER": "FLOAT64",
    "BOOL": "BOOL",
    "BOOLEAN": "BOOL",
    "DATE": "DATE",
    "DATETIME": "DATETIME",
    "TIMESTAMP": "TIMESTAMP",
    "BLOB": "BYTES",
    "TEXT": "STRING",
    "VARCHAR": "STRING",
    "CHAR": "STRING",
    "STRING": "STRING",
}


def _validate_relative_ref(raw_ref: str, label: str) -> pathlib.PurePosixPath:
  """Validates that `raw_ref` is a safe, traversal-free relative path string."""
  # Trim surrounding whitespace before inspecting structural path boundaries.
  cleaned = raw_ref.strip()
  if not cleaned:
    raise CloudGCPError(f"Empty {label} path reference.")
  # Reject NUL bytes, Windows backslashes, absolute roots, and drive letters.
  # Blocking backslashes cross-platform prevents `..\` traversal on POSIX too.
  if (
      "\x00" in cleaned
      or "\\" in cleaned
      or cleaned.startswith("/")
      or re.match(r"^[A-Za-z]:", cleaned)
  ):
    raise CloudGCPError(f"Unsafe or absolute {label} path rejected: '{cleaned}'.")
  # Parse strictly as a POSIX relative path and forbid `.` or `..` segments.
  pure = pathlib.PurePosixPath(cleaned)
  if any(part in {".", ".."} for part in pure.parts):
    raise CloudGCPError(
        f"Path traversal segment forbidden in {label}: '{cleaned}'."
    )
  return pure


def _resolve_confined_path(
    base_dir: pathlib.Path,
    raw_ref: str,
    label: str,
) -> pathlib.Path:
  """Resolves `raw_ref` strictly inside `base_dir` via `Path.is_relative_to`."""
  # Fail closed on syntactically unsafe references prior to filesystem stat.
  pure = _validate_relative_ref(raw_ref, label)
  resolved_base = base_dir.resolve()

  # Walk each path component before resolving to block intermediate symlinks.
  # Checking every segment closes symlink-directory escape vectors.
  cursor = resolved_base
  for part in pure.parts:
    cursor = cursor / part
    if cursor.is_symlink():
      raise CloudGCPError(f"Symlink escape forbidden in {label}: '{raw_ref}'.")

  # Canonicalize final path and verify strict `is_relative_to` containment.
  resolved_target = cursor.resolve()
  if not resolved_target.is_relative_to(resolved_base):
    raise CloudGCPError(f"Target {label} escapes allowed root directory.")
  return resolved_target


def resolve_external_knowledge_file(
    split_dir: pathlib.Path,
    knowledge_ref: str,
    knowledge_subdir: str = "documents",
    strict: bool = True,
    max_bytes: int = _MAX_KNOWLEDGE_BYTES,
) -> str:
  """Loads an external knowledge markdown/text file strictly inside `split_dir`.

  Args:
    split_dir: Root directory containing the Spider 2.0-Lite split.
    knowledge_ref: Relative filename from the task's `external_knowledge` field.
    knowledge_subdir: Primary subdirectory holding knowledge documents.
    strict: When True, raises `CloudGCPError` if the referenced file is absent.
    max_bytes: Maximum allowed document byte length before failing closed.

  Returns:
    UTF-8 text contents of the external knowledge file (or `""` if missing and
    `strict=False`).

  Raises:
    CloudGCPError: If `knowledge_ref` attempts path traversal, touches a
      symlink, exceeds `max_bytes`, or is missing when `strict=True`.
  """
  # Validate `knowledge_ref` syntactically before probing any candidate folder.
  _validate_relative_ref(knowledge_ref, "external_knowledge")
  resolved_split = split_dir.resolve()

  # Probe primary `knowledge_subdir`, then `external_knowledge`, then split root.
  # Keeps compatibility with public Spider 2.0-Lite archive directory layouts.
  candidate_dirs: list[pathlib.Path] = []
  if knowledge_subdir.strip():
    primary_dir = _resolve_confined_path(
        resolved_split, knowledge_subdir, "knowledge_subdir"
    )
    if primary_dir.is_dir():
      candidate_dirs.append(primary_dir)
  alt_dir = resolved_split / "external_knowledge"
  if not alt_dir.is_symlink() and alt_dir.is_dir() and alt_dir not in candidate_dirs:
    candidate_dirs.append(alt_dir.resolve())
  candidate_dirs.append(resolved_split)

  # Resolve candidate within each confined root and pick the first real file.
  resolved_file: pathlib.Path | None = None
  for base in candidate_dirs:
    candidate = _resolve_confined_path(base, knowledge_ref, "external_knowledge")
    # Double-check containment against the outer split root as defense in depth.
    if not candidate.is_relative_to(resolved_split):
      raise CloudGCPError("External knowledge path escapes Spider 2.0 split root.")
    if candidate.is_file():
      resolved_file = candidate
      break

  # Fail closed on missing documents in strict mode; log warning in lenient mode.
  if resolved_file is None:
    if strict:
      raise CloudGCPError(
          f"External knowledge file not found in split: '{knowledge_ref}'."
      )
    _LOGGER.warning("Optional external knowledge file missing: %s", knowledge_ref)
    return ""

  # Enforce byte ceiling prior to loading UTF-8 text into prompt context memory.
  try:
    size_bytes = resolved_file.stat().st_size
    if size_bytes > max_bytes:
      raise CloudGCPError(
          f"External knowledge file exceeds max size ({size_bytes} > {max_bytes})."
      )
    return resolved_file.read_text(encoding="utf-8").strip()
  except (OSError, UnicodeDecodeError) as err:
    raise CloudGCPError(
        f"Failed reading external knowledge file '{knowledge_ref}'."
    ) from err


def infer_spider2_dialect(entry: Mapping[str, object]) -> str:
  """Infers canonical SQL dialect (`'bigquery'`, `'snowflake'`, `'sqlite'`).

  Args:
    entry: Parsed JSON dictionary for one Spider 2.0-Lite task line.

  Returns:
    Lowercase canonical dialect identifier string.
  """
  # Honor explicit dialect keys first when present in custom or extended splits.
  for key in ("dialect", "sql_dialect", "engine"):
    raw_val = entry.get(key)
    if isinstance(raw_val, str) and raw_val.strip():
      norm = raw_val.strip().lower()
      # Normalize GoogleSQL/BQ aliases onto canonical `'bigquery'`.
      return "bigquery" if norm in {"bq", "googlesql", "bigquery"} else norm

  # Fall back to official public Spider 2.0-Lite `instance_id` naming prefixes.
  # Public splits tag BigQuery as `bq*`, Snowflake as `sf*`, SQLite as `local*`.
  inst = str(entry.get("instance_id", "")).strip().lower()
  if inst.startswith("bq"):
    return "bigquery"
  if inst.startswith("sf"):
    return "snowflake"
  if inst.startswith("local"):
    return "sqlite"
  return "unknown"


def _parse_jsonl_records(raw_text: str) -> list[dict[str, object]]:
  """Parses Spider 2.0-Lite JSONL (or JSON array) text into record dicts."""
  stripped = raw_text.strip()
  if not stripped:
    return []
  # Support JSON array exports alongside canonical line-delimited JSONL files.
  if stripped.startswith("["):
    try:
      parsed = json.loads(stripped)
    except json.JSONDecodeError as err:
      raise CloudGCPError("Malformed JSON array in Spider 2.0-Lite split.") from err
    if not isinstance(parsed, list):
      raise CloudGCPError("Expected JSON array in Spider 2.0-Lite split.")
    return [row for row in parsed if isinstance(row, dict)]

  # Parse each non-blank line independently to report exact line numbers on error.
  records: list[dict[str, object]] = []
  for line_no, line in enumerate(stripped.splitlines(), start=1):
    cleaned = line.strip()
    if not cleaned:
      continue
    try:
      obj = json.loads(cleaned)
    except json.JSONDecodeError as err:
      raise CloudGCPError(
          f"Malformed JSONL at line {line_no} of Spider 2.0-Lite split."
      ) from err
    # Reject primitive or array lines that violate Spider 2.0 record schema.
    if not isinstance(obj, dict):
      raise CloudGCPError(
          f"Expected JSON object at line {line_no} of Spider 2.0-Lite split."
      )
    records.append(obj)
  return records


def _load_optional_gold_sql(
    entry: Mapping[str, object],
    instance_id: str,
    gold_dir: pathlib.Path | None,
) -> str:
  """Resolves inline or file-backed gold SQL confined inside `gold_dir`."""
  # Prefer inline reference SQL keys when embedded directly in the JSONL record.
  for key in ("gold_sql", "SQL", "sql"):
    raw_sql = entry.get(key)
    if isinstance(raw_sql, str) and raw_sql.strip():
      return raw_sql.strip()
  # Refuse file lookup if `instance_id` fails strict filename allow-list checks.
  if gold_dir is None or not _SAFE_INSTANCE_ID_RE.match(instance_id):
    return ""
  # Confine `<instance_id>.sql` lookup strictly within `gold_dir`.
  candidate = _resolve_confined_path(gold_dir, f"{instance_id}.sql", "gold_sql")
  if not candidate.is_file():
    return ""
  try:
    return candidate.read_text(encoding="utf-8").strip()
  except (OSError, UnicodeDecodeError) as err:
    raise CloudGCPError(
        f"Failed reading gold SQL for instance '{instance_id}'."
    ) from err


def load_spider2_lite_bigquery(
    split_dir: pathlib.Path,
    jsonl_filename: str = "spider2-lite.jsonl",
    knowledge_subdir: str = "documents",
    gold_sql_subdir: str | None = None,
    dialect_filter: str = "bigquery",
    strict_knowledge_files: bool = True,
) -> tuple[Spider2Task, ...]:
  """Loads public Spider 2.0-Lite BigQuery tasks with strict path confinement.

  Args:
    split_dir: Root directory containing `spider2-lite.jsonl` and documents.
    jsonl_filename: Relative JSONL split filename inside `split_dir`.
    knowledge_subdir: Relative subdirectory holding external knowledge files.
    gold_sql_subdir: Optional relative directory holding `<instance_id>.sql`.
    dialect_filter: Target dialect (`'bigquery'` by default, or `'*'` for all).
    strict_knowledge_files: When True, missing referenced knowledge files fail.

  Returns:
    Immutable tuple of `Spider2Task` objects matching `dialect_filter`.

  Raises:
    CloudGCPError: If required files are missing, malformed, or attempt path
      traversal outside `split_dir`.
  """
  # Canonicalize outer root once so every nested path check shares one anchor.
  resolved_root = split_dir.resolve()
  if not resolved_root.is_dir():
    raise CloudGCPError("Spider 2.0-Lite split directory does not exist.")

  # Confine JSONL split and optional gold directory strictly inside `split_dir`.
  jsonl_path = _resolve_confined_path(resolved_root, jsonl_filename, "jsonl_file")
  if not jsonl_path.is_file():
    raise CloudGCPError(f"Spider 2.0-Lite JSONL file not found: '{jsonl_filename}'.")

  # Validate optional gold SQL directory before iterating benchmark entries.
  gold_dir: pathlib.Path | None = None
  if gold_sql_subdir is not None and gold_sql_subdir.strip():
    candidate_gold = _resolve_confined_path(
        resolved_root, gold_sql_subdir, "gold_sql_subdir"
    )
    if candidate_gold.is_dir():
      gold_dir = candidate_gold

  # Read and parse UTF-8 JSONL payload, chaining any I/O failure cleanly.
  try:
    raw_text = jsonl_path.read_text(encoding="utf-8")
  except (OSError, UnicodeDecodeError) as err:
    raise CloudGCPError("Failed reading Spider 2.0-Lite JSONL split.") from err

  records = _parse_jsonl_records(raw_text)
  target_dialect = dialect_filter.strip().lower()
  tasks: list[Spider2Task] = []

  # Filter records to requested dialect and hydrate external knowledge + gold SQL.
  for idx, entry in enumerate(records):
    dialect = infer_spider2_dialect(entry)
    if target_dialect != "*" and dialect != target_dialect:
      continue

    # Enforce presence of core benchmark fields on every retained task.
    instance_id = str(entry.get("instance_id", "")).strip()
    db_id = str(entry.get("db", entry.get("db_id", ""))).strip()
    question = str(entry.get("question", "")).strip()
    if not instance_id or not db_id or not question:
      raise CloudGCPError(
          f"Spider 2.0-Lite record {idx} missing instance_id, db, or question."
      )

    # Resolve optional external knowledge file with strict traversal rejection.
    raw_ek = entry.get("external_knowledge")
    knowledge_text = ""
    if isinstance(raw_ek, str) and raw_ek.strip():
      knowledge_text = resolve_external_knowledge_file(
          resolved_root,
          raw_ek.strip(),
          knowledge_subdir=knowledge_subdir,
          strict=strict_knowledge_files,
      )

    # Attach optional gold SQL and emit immutable Spider2Task contract.
    gold_sql = _load_optional_gold_sql(entry, instance_id, gold_dir)
    tasks.append(
        Spider2Task(
            instance_id=instance_id,
            db_id=db_id,
            question=question,
            external_knowledge=knowledge_text,
            dialect=dialect,
            gold_sql=gold_sql,
        )
    )

  # Emit structured debug telemetry using lazy %-formatting.
  _LOGGER.debug(
      "Loaded %d Spider 2.0-Lite tasks (dialect='%s') from %s.",
      len(tasks),
      target_dialect,
      jsonl_path.name,
  )
  return tuple(tasks)


def sanitize_bigquery_identifier(
    raw_name: str,
    fallback_prefix: str = "t",
) -> str:
  """Converts a SQLite or BIRD identifier into a safe BigQuery identifier.

  Args:
    raw_name: Original table, dataset, or column name.
    fallback_prefix: ASCII prefix prepended when `raw_name` begins with a digit.

  Returns:
    Deterministic BigQuery-compatible identifier matching `[A-Za-z_][A-Za-z0-9_]*`.
  """
  # Replace spaces, hyphens, and punctuation with underscores deterministically.
  cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", raw_name.strip().strip("`"))
  cleaned = re.sub(r"_+", "_", cleaned).strip("_")
  # Guard against empty names or leading digits disallowed by BigQuery syntax.
  if not cleaned:
    return f"{fallback_prefix}_unnamed"
  if cleaned[0].isdigit():
    cleaned = f"{fallback_prefix}_{cleaned}"
  # Respect BigQuery's 1024-character dataset/table identifier length limit.
  return cleaned[:1024]


def map_bird_schema_to_bq_tables(
    schema: DatabaseSchema,
    project_id: str,
    dataset_prefix: str = "bird",
    dataset_override: str | None = None,
) -> dict[str, str]:
  """Deterministically maps BIRD `DatabaseSchema` tables onto BigQuery FQNs.

  Args:
    schema: Public BIRD `DatabaseSchema` containing physical SQLite tables.
    project_id: Target Google Cloud project ID hosting the BigQuery dataset.
    dataset_prefix: Optional dataset name prefix (e.g., `'bird'` ->
      `'bird_california_schools'`).
    dataset_override: Optional explicit BigQuery dataset ID overriding
      `dataset_prefix` + `schema.db_id`.

  Returns:
    Ordered dictionary mapping each physical BIRD table name to its fully
    qualified BigQuery `'project_id.dataset_id.table_id'` identifier.

  Raises:
    CloudGCPError: If `project_id` is invalid or `schema` contains no tables.
  """
  # Validate target GCP project ID before constructing any BigQuery FQN.
  try:
    proj = validate_gcp_project_id(project_id)
  except LLMAdapterAuthError as err:
    raise CloudGCPError(
        "Invalid Google Cloud project ID for BIRD-to-BigQuery mapping."
    ) from err

  # Reject empty schemas so callers never submit zero-table CA payloads.
  if not schema.tables:
    raise CloudGCPError(f"DatabaseSchema '{schema.db_id}' has no tables to map.")

  # Construct deterministic dataset ID honoring optional caller override.
  if dataset_override is not None and dataset_override.strip():
    dataset_id = sanitize_bigquery_identifier(dataset_override, fallback_prefix="ds")
  else:
    clean_db = sanitize_bigquery_identifier(schema.db_id, fallback_prefix="db")
    clean_pfx = (
        sanitize_bigquery_identifier(dataset_prefix, fallback_prefix="ds")
        if dataset_prefix.strip()
        else ""
    )
    dataset_id = f"{clean_pfx}_{clean_db}" if clean_pfx else clean_db

  # Assign unique sanitized table identifiers while preserving schema order.
  # Disambiguate post-sanitization collisions (`_2`, `_3`) deterministically.
  mapping: dict[str, str] = {}
  used_bq_names: set[str] = set()
  for table in schema.tables:
    base_tbl = sanitize_bigquery_identifier(table.name, fallback_prefix="tbl")
    candidate = base_tbl
    suffix = 2
    while candidate.lower() in used_bq_names:
      candidate = f"{base_tbl}_{suffix}"
      suffix += 1
    used_bq_names.add(candidate.lower())
    mapping[table.name] = f"{proj}.{dataset_id}.{candidate}"

  return mapping


def _sqlite_type_to_bq_type(raw_type: str) -> str:
  """Maps a SQLite declared column affinity to its canonical BigQuery type."""
  cleaned = raw_type.strip().upper()
  # Strip precision parameters like `VARCHAR(64)` before dictionary lookup.
  base_tok = re.split(r"[\s(]", cleaned, maxsplit=1)[0]
  return _SQLITE_TO_BQ_TYPE.get(base_tok, "STRING")


def render_bq_catalog_context(
    schema: DatabaseSchema,
    project_id: str,
    dataset_prefix: str = "bird",
    dataset_override: str | None = None,
) -> str:
  """Renders a GoogleSQL Knowledge Catalog summary with descriptions & bounds.

  Args:
    schema: Enriched BIRD `DatabaseSchema` with descriptions, bounds, and FKs.
    project_id: Target Google Cloud project ID hosting the BigQuery dataset.
    dataset_prefix: Optional dataset name prefix.
    dataset_override: Optional explicit dataset ID override.

  Returns:
    Formatted GoogleSQL catalog string ready for
    `ConversationalAnalyticsConfig.catalog_context`.
  """
  # Reuse deterministic table mapping so DDL names match `tableReferences`.
  table_map = map_bird_schema_to_bq_tables(
      schema,
      project_id=project_id,
      dataset_prefix=dataset_prefix,
      dataset_override=dataset_override,
  )
  # Render GoogleSQL CREATE TABLE DDL enriched with PK, descriptions, and bounds.
  blocks: list[str] = []
  for table in schema.tables:
    fqn = table_map[table.name]
    col_lines: list[str] = []
    for col in table.columns:
      bq_type = _sqlite_type_to_bq_type(col.data_type)
      notes: list[str] = []
      if col.is_primary_key:
        notes.append("PK")
      if col.description.strip():
        notes.append(col.description.strip())
      # Attach MIN..MAX domain bounds to ground temporal and numeric filters.
      if col.value_range is not None:
        notes.append(f"range: {col.value_range[0]}..{col.value_range[1]}")
      # Cap sample literals to 3 examples per column to keep prompts compact.
      if col.value_examples:
        sample_str = ", ".join(repr(v) for v in col.value_examples[:3])
        notes.append(f"examples: [{sample_str}]")
      comment = f"  -- {'; '.join(notes)}" if notes else ""
      col_lines.append(f"  `{col.name}` {bq_type},{comment}")
    blocks.append(f"CREATE TABLE `{fqn}` (\n" + "\n".join(col_lines) + "\n);")

  # Append explicit foreign-key join guidance when present in the BIRD schema.
  if schema.foreign_keys:
    fk_lines = [
        f"-- JOIN `{table_map.get(fk.source_table, fk.source_table)}`.`{fk.source_column}`"
        f" = `{table_map.get(fk.target_table, fk.target_table)}`.`{fk.target_column}`"
        for fk in schema.foreign_keys
    ]
    blocks.append("-- Foreign-Key Relationships:\n" + "\n".join(fk_lines))

  return "\n\n".join(blocks)
