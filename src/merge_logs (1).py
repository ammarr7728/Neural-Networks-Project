"""Merge two experiment folders into one experiment table (spec 3.5: one log).

Copies the team's rows and curves as they are, then adds the rows and curves of
another author. Run IDs of the added author get a prefix (e.g. shada_run_003) so
IDs never collide, and the curve files are renamed to match. Nothing is
overwritten: the merged log goes to a new folder.

Author: Experimentation Engineer (role 5)
"""
import shutil
from pathlib import Path

import pandas as pd


def merge_logs(own_dir, team_dir, out_dir, prefix="shada"):
    """Write out_dir/experiment_log.csv (+ curves/) combining team_dir and own_dir.

    Returns the merged DataFrame. Rows already merged earlier are not duplicated.
    """
    own_dir, team_dir, out_dir = Path(own_dir), Path(team_dir), Path(out_dir)
    (out_dir / "curves").mkdir(parents=True, exist_ok=True)

    def read(folder):
        f = folder / "experiment_log.csv"
        return pd.read_csv(f, dtype={"config_hash": str}) if f.exists() else pd.DataFrame()

    team, own = read(team_dir), read(own_dir)
    if not own.empty:
        own = own.copy()
        old_ids = own["run_id"].tolist()
        own["run_id"] = [r if r.startswith(prefix + "_") else f"{prefix}_{r}" for r in old_ids]
        for old, new in zip(old_ids, own["run_id"]):
            for ext in (".json", "_plot.png"):
                src = own_dir / "curves" / f"{old}{ext}"
                if src.exists():
                    shutil.copy(src, out_dir / "curves" / f"{new}{ext}")
    if not team.empty:
        for f in (team_dir / "curves").glob("*"):
            shutil.copy(f, out_dir / "curves" / f.name)

    merged = pd.concat([team, own], ignore_index=True)
    merged = merged.drop_duplicates(subset="run_id", keep="first")
    merged.to_csv(out_dir / "experiment_log.csv", index=False)
    return merged
