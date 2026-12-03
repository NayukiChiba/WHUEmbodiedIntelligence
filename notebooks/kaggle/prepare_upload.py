"""在系统临时目录生成 Kaggle Notebook 提交文件。"""

import json
import os
import shutil
from pathlib import Path
from tempfile import mkdtemp

username = os.environ.get("KAGGLE_USERNAME", "").strip()
if not username:
    raise SystemExit("请在本地 .env 中填写 KAGGLE_USERNAME")

notebook_dir = Path(__file__).resolve().parent
metadata = json.loads(
    (notebook_dir / "kernel-metadata.template.json").read_text(encoding="utf-8")
)
metadata["id"] = f"{username}/{metadata['id']}"

upload_dir = Path(mkdtemp(prefix="whu-kaggle-upload-"))
shutil.copy2(notebook_dir / metadata["code_file"], upload_dir)
(upload_dir / "kernel-metadata.json").write_text(
    json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
print(upload_dir)
