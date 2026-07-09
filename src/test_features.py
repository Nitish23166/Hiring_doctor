# src/test_features.py

from parser import load_candidates
from feature_extractor import *

path = r"C:\Users\nitish kumar yadav\Downloads\[PUB] India_runs_data_and_ai_challenge\[PUB] India_runs_data_and_ai_challenge\India_runs_data_and_ai_challenge\candidates.jsonl"

candidate = next(load_candidates(path))

print("ID:", candidate["candidate_id"])

print("\nExperience:")
print(get_total_experience(candidate))

print("\nNotice Period:")
print(get_notice_period(candidate))

print("\nOpen To Work:")
print(open_to_work(candidate))

print("\nSkills:")
print(extract_skill_names(candidate)[:10])

print("\nCandidate Text Preview:")
print(build_candidate_text(candidate)[:500])