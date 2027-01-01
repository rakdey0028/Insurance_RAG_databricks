# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
dbutils.widgets.text(
    "documents_table",
    "insurance_rag.raw.document_versions"
)

DOCUMENTS_TABLE = dbutils.widgets.get("documents_table")

print("Reading documents from:", DOCUMENTS_TABLE)

# COMMAND ----------

dbutils.widgets.text(
    "parsed_table",
    "insurance_rag.raw.parsed_documents"
)

PARSED_TABLE = dbutils.widgets.get("parsed_table")

# COMMAND ----------

import mlflow
import copy
import json
from pyspark.sql import functions as F

PARSING_VERSION = "page_scoped_tables_v1"

dbutils.widgets.text(
    "mlflow_experiment_path",
    "/Shared/insurance_rag_document_processing"
)

EXPERIMENT_PATH = dbutils.widgets.get("mlflow_experiment_path")

mlflow.set_tracking_uri("databricks")
mlflow.set_experiment(EXPERIMENT_PATH)

print(f"MLflow experiment: {EXPERIMENT_PATH}")

# COMMAND ----------

from pyspark.sql import functions as F

documents_to_parse_df = (
    spark.table(DOCUMENTS_TABLE)
    # Existing versions with the older parsing strategy are migrated once.
    .select(
        "document_id",
        "version_id",
        "original_file_name",
        "content_sha256",
        "source_document",
    )
)

display(
    documents_to_parse_df.select(
        "original_file_name",
        "document_id",
        "version_id",
        F.col("source_document.uri").alias("managed_file_uri"),
        F.col("source_document.size").alias("size_bytes"),
    )
)

# COMMAND ----------

# If results already exist, skip versions already stored.
if spark.catalog.tableExists(PARSED_TABLE):
    existing_results_df = (
        spark.table(PARSED_TABLE)
        .filter(
            F.expr("parsed_document:metadata.pipeline_parsing_version::STRING")
            == PARSING_VERSION
        )
        .select("document_id", "version_id")
        .distinct()
    )

    pending_documents_df = documents_to_parse_df.join(
        existing_results_df,
        on=["document_id", "version_id"],
        how="left_anti",
    )
else:
    pending_documents_df = documents_to_parse_df


if pending_documents_df.isEmpty():
    print("No new document versions to parse.")
    pending_documents_df.select(
        "document_id", "version_id"
    ).createOrReplaceTempView("parsed_this_run")

else:
    # Parse normally, then retry table-bearing pages individually.
    # Python only combines the returned JSON; ai_parse_document reads the PDF.
    output_rows = []
    for document in pending_documents_df.select(
        "document_id", "version_id", "original_file_name", "content_sha256"
    ).collect():
        one_document_df = spark.table(DOCUMENTS_TABLE).filter(
            (F.col("document_id") == document["document_id"])
            & (F.col("version_id") == document["version_id"])
        )
        if one_document_df.limit(2).count() != 1:
            raise ValueError("Expected one registry row per document version.")

        def parse_document(page_number=None):
            page_option = (
                f", 'pageRange', '{page_number}'"
                if page_number is not None else ""
            )
            value = one_document_df.selectExpr(f"""
                CAST(ai_parse_document(
                    source_document,
                    map('version', '2.0', 'enableWordBoxes', 'true'
                        {page_option})
                ) AS STRING) AS result
            """).first()["result"]
            result = json.loads(value)
            if result.get("error_status") or not result.get("document", {}).get("elements"):
                raise ValueError("Parser returned errors or no elements.")
            return result

        original = parse_document()
        elements = original["document"]["elements"]

        def pages_of(element):
            return {
                box["page_id"] for box in (element.get("bbox") or [])
                if box.get("page_id") is not None
            }

        table_pages = set()
        for element in elements:
            if element.get("type") == "table":
                if not pages_of(element):
                    raise ValueError("A table has no source page information.")
                table_pages.update(pages_of(element))

        # Include all pages of any element crossing a replacement boundary.
        while True:
            expanded = set(table_pages)
            for element in elements:
                if pages_of(element) & table_pages:
                    expanded.update(pages_of(element))
            if expanded == table_pages:
                break
            table_pages = expanded

        merged_elements = [
            (min(pages_of(e)) if pages_of(e) else -1, position, e)
            for position, e in enumerate(elements)
            if not (pages_of(e) & table_pages)
        ]
        for page_id in sorted(table_pages):
            # Parser page_id is zero-based; pageRange is one-based.
            page_result = parse_document(page_id + 1)
            if {p["id"] for p in page_result["document"]["pages"]} != {page_id}:
                raise ValueError("Unexpected page IDs in page-scoped output.")
            page_elements = page_result["document"]["elements"]
            if any(e.get("type") == "table" and page_id in pages_of(e) for e in elements):
                if not any(e.get("type") == "table" for e in page_elements):
                    raise ValueError("A previously detected table disappeared on retry.")
            merged_elements.extend(
                (page_id, position, e)
                for position, e in enumerate(page_elements)
            )

        merged_elements.sort(key=lambda item: (item[0], item[1]))
        corrected = copy.deepcopy(original)
        corrected["document"]["elements"] = []
        for new_id, (_, _, e) in enumerate(merged_elements):
            element = copy.deepcopy(e)
            element["id"] = new_id
            corrected["document"]["elements"].append(element)
        corrected.setdefault("metadata", {})["pipeline_parsing_version"] = PARSING_VERSION

        output_rows.append((
            document["document_id"], document["version_id"],
            document["original_file_name"], document["content_sha256"],
            json.dumps(corrected)
        ))

    parsed_df = (
        spark.createDataFrame(output_rows, """
            document_id STRING, version_id STRING,
            original_file_name STRING, content_sha256 STRING,
            parsed_json STRING
        """)
        .withColumn("parsed_document", F.expr("parse_json(parsed_json)"))
        .withColumn("parsed_at", F.current_timestamp())
        .withColumn("parser_schema_version", F.lit("2.0"))
        .select(
            "document_id",
            "version_id",
            "original_file_name",
            "content_sha256",
            "parser_schema_version",
            "parsed_at",
            "parsed_document",
        )
    )

    parsed_df.createOrReplaceTempView("parsed_results_to_save")
    parsed_df.select("document_id", "version_id").createOrReplaceTempView("parsed_this_run")

    # Update the existing document-version row; do not append duplicate versions.
    if spark.catalog.tableExists(PARSED_TABLE):
        spark.sql(f"""
            MERGE INTO {PARSED_TABLE} target
            USING parsed_results_to_save source
            ON target.document_id = source.document_id
               AND target.version_id = source.version_id
            WHEN MATCHED THEN UPDATE SET
                target.original_file_name = source.original_file_name,
                target.content_sha256 = source.content_sha256,
                target.parser_schema_version = source.parser_schema_version,
                target.parsed_at = source.parsed_at,
                target.parsed_document = source.parsed_document
            WHEN NOT MATCHED THEN INSERT *
        """)
    else:
        parsed_df.write.format("delta").mode("append").saveAsTable(PARSED_TABLE)

    print(f"Parser results saved to {PARSED_TABLE}")

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from insurance_rag.raw.parsed_documents

# COMMAND ----------

parsing_summary_df = spark.sql(f"""
    SELECT
        document_id,
        version_id,
        original_file_name,

        size(
            CAST(parsed_document:document.pages AS ARRAY<VARIANT>)
        ) AS page_count,

        size(
            CAST(parsed_document:document.elements AS ARRAY<VARIANT>)
        ) AS element_count,

        parsed_document:error_status AS error_status

    FROM {PARSED_TABLE}
""")

display(parsing_summary_df)

# COMMAND ----------

elements_df = spark.sql(f"""
    SELECT
        p.document_id,
        p.version_id,
        p.original_file_name,

        e.value:id::INT AS element_id,
        e.value:type::STRING AS element_type,
        e.value:content::STRING AS content,
        e.value:confidence::DOUBLE AS confidence,

        e.value:bbox AS page_locations

    FROM {PARSED_TABLE} AS p,
         LATERAL variant_explode(
             p.parsed_document:document.elements
         ) AS e
""")

display(
    elements_df
    .orderBy("original_file_name", "version_id", "element_id")
    .limit(30)
)

# COMMAND ----------

# Identify the latest committed snapshot.
parsed_table_version = (
    spark.sql(f"DESCRIBE HISTORY {PARSED_TABLE}")
    .select("version")
    .orderBy(F.desc("version"))
    .first()["version"]
)

# Read that exact snapshot.
parsed_snapshot_df = (
    spark.read
    .option("versionAsOf", parsed_table_version)
    .table(PARSED_TABLE)
)

# Extract basic counts for each saved document version.
parse_health_df = parsed_snapshot_df.selectExpr(
    "document_id",
    "version_id",
    "original_file_name",
    """
    size(
        CAST(parsed_document:document.pages AS ARRAY<VARIANT>)
    ) AS page_count
    """,
    """
    size(
        CAST(parsed_document:document.elements AS ARRAY<VARIANT>)
    ) AS element_count
    """
)

display(parse_health_df)

# COMMAND ----------

table_elements_df = spark.sql(f"""
    SELECT
        p.document_id,
        p.version_id,
        p.original_file_name,

        e.value:id::INT AS element_id,

        -- Parser page_id is zero-based, so add 1 for the PDF page number.
        e.value:bbox[0]:page_id::INT + 1 AS pdf_page_number,

        e.value:confidence::DOUBLE AS confidence,
        e.value:content::STRING AS table_html

    FROM {PARSED_TABLE} AS p,
         LATERAL variant_explode(
             p.parsed_document:document.elements
         ) AS e

    WHERE e.value:type::STRING = 'table'
""")

display(
    table_elements_df.orderBy(
        "original_file_name",
        "pdf_page_number",
        "element_id"
    )
)

# COMMAND ----------

parse_validation_base_df = parsed_snapshot_df.selectExpr(
    "document_id",
    "version_id",
    "original_file_name",

    """
    size(
        CAST(parsed_document:document.pages AS ARRAY<VARIANT>)
    ) AS page_count
    """,

    """
    size(
        CAST(parsed_document:document.elements AS ARRAY<VARIANT>)
    ) AS element_count
    """,

    """
    size(
        CAST(parsed_document:error_status AS ARRAY<VARIANT>)
    ) AS parser_error_count
    """,

    """
    parsed_document:error_status IS NOT NULL
    AS error_status_available
    """
)

parse_validation_df = (
    parse_validation_base_df
    .withColumn(
        "parse_status",
        F.when(
            F.col("page_count").isNull() |
            (F.col("page_count") <= 0),
            F.lit("PARSE_FAILED")
        )
        .when(
            F.col("element_count").isNull() |
            (F.col("element_count") <= 0),
            F.lit("PARSE_FAILED")
        )
        .when(
            F.col("parser_error_count") > 0,
            F.lit("PARSED_WITH_WARNINGS")
        )
        .otherwise(
            F.lit("PARSED")
        )
    )
    .withColumn(
        "validation_message",
        F.when(
            F.col("page_count").isNull() |
            (F.col("page_count") <= 0),
            F.lit("No parsed pages were produced")
        )
        .when(
            F.col("element_count").isNull() |
            (F.col("element_count") <= 0),
            F.lit("No parsed elements were produced")
        )
        .when(
            F.col("parser_error_count") > 0,
            F.concat(
                F.lit("Parser reported "),
                F.col("parser_error_count").cast("string"),
                F.lit(" error(s)")
            )
        )
        .otherwise(
            F.lit("Parsed output is structurally usable")
        )
    )
)

display(parse_validation_df)

# COMMAND ----------

parse_validation_df.select(
    "document_id",
    "version_id",
    "parse_status"
).createOrReplaceTempView("parse_status_updates")

# COMMAND ----------

spark.sql(f"""
    MERGE INTO {DOCUMENTS_TABLE} AS target
    USING parse_status_updates AS source

    ON  target.document_id = source.document_id
    AND target.version_id  = source.version_id

    WHEN MATCHED
    THEN UPDATE SET
         target.processing_status = source.parse_status
""")
