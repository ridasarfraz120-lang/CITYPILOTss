"""python scripts/project_instance.py   ->  prints the project instance (same layout idea as `oel_instance.py --project <CMS IDs>`), derived from the saved group's CMS IDs.
If your instructor's script printed different numbers, put them in data/project_settings.json (same key names) and they replace the derived ones."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data import loader as D
from algorithms.tower.settings import project_settings, EVENTS
inst = D.load_instance(); s = project_settings(inst)
print(D.stamp(inst)); print("source:", s["source"])
print(json.dumps({k: v for k, v in s.items() if k != "source"}, indent=2))
print("event descriptions:"); [print(f"  {e}: {EVENTS[e]}") for e in s["disruption_events"]]
