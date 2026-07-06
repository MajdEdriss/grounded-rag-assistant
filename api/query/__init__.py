"""Query pipeline: question -> grounded, cited answer with a faithfulness flag.

Steps (see docs/architecture.md section 8 and docs/concepts.md C5-C16):
    retrieve -> (rerank) -> build grounded prompt -> generate -> faithfulness check
"""
