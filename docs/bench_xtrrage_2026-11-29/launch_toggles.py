"""Run the 03 API with the fast encoder and/or async inference log switched off (bench only)."""
import os, sys
mode = sys.argv[1]  # "sklearn" | "fastpath"
log_mode = sys.argv[2] if len(sys.argv) > 2 else "async"  # "async" | "sync"
import uvicorn
from ml_pipeline import serve
if mode == "sklearn":
    serve.FAST_PATH_MAX_ROWS = 0  # every request goes through the sklearn pipeline
if log_mode == "sync":
    orig = serve.InferenceLog.write
    def write_sync(self, records, proba, version):
        orig(self, records, proba, version)
        self.queue.join()  # block the request until the line is written
    serve.InferenceLog.write = write_sync
uvicorn.run(serve.app, host="127.0.0.1", port=8020, log_level="warning")
