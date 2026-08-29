from __future__ import annotations

import json
from pathlib import Path


def test_kaggle_notebook_downloads_unique_drive_ids():
    notebook = json.loads((Path(__file__).resolve().parents[1] / "kaggle_scorer_notebook.ipynb").read_text())
    download_cell = "".join(notebook["cells"][3]["source"])
    assert "gdown.download(id=file_id" in download_cell
    assert "download_folder" not in download_cell
    assert download_cell.count(".pt'") >= 1
    for file_id in (
        "1euxWy_HBio9M61_Q-qJoTtzfg7777ByP",
        "1bpHpqjCcbZTrHTu9icjQc5PlEVPHh76g",
        "12FYqL7vAjBJT6hfAfa_9OP6E1uQHicy4",
        "1Cr4PHk1jDubP51JXfjcGXVm6NsNNOQKC",
        "1Pa_P-l5WVMC5C7x_UBO6Wjrob7Ukt76v",
    ):
        assert file_id in download_cell
