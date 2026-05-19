from flask import Flask, request, jsonify

import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =====================================================
# FLASK APP
# =====================================================

app = Flask(__name__)

# =====================================================
# LOAD DATASET
# =====================================================

df = pd.read_csv("freelancer_dataset.csv")

# =====================================================
# NORMALIZE SKILLS
# =====================================================

def normalize_skills(s):

    return " ".join(
        t.strip().lower().replace(" ", "_")
        for t in str(s).split(",")
    )

df["skills_normalized"] = df["skills"].apply(
    normalize_skills
)

# =====================================================
# TF-IDF MODEL
# =====================================================

tfidf = TfidfVectorizer()

tfidf_matrix = tfidf.fit_transform(
    df["skills_normalized"]
)

print("====================================")
print("ML MODEL LOADED SUCCESSFULLY")
print("Total Freelancers:", len(df))
print("====================================")

# =====================================================
# API
# =====================================================

@app.route("/")
def home():

    return {
        "message": "ML API RUNNING"
    }

# =====================================================
# RANK BIDS
# =====================================================

@app.route("/rank-bids", methods=["POST"])
def rank_bids():

    data = request.json

    required_skills = data["required_skills"]

    bids = data["bids"]

    bid_df = pd.DataFrame(bids)

    # normalize skills
    bid_df["skills_normalized"] = bid_df[
        "skills"
    ].apply(normalize_skills)

    # freelancer vectors
    freelancer_vectors = tfidf.transform(
        bid_df["skills_normalized"]
    )

    # project/job vector
    job_vector = tfidf.transform(
        [normalize_skills(required_skills)]
    )

    # cosine similarity
    similarity = cosine_similarity(
        job_vector,
        freelancer_vectors
    ).flatten()

    # final score
    bid_df["score"] = (
        0.7 * similarity +
        0.2 * (bid_df["rating"] / 5.0) +
        0.1 * (bid_df["experience"] / 10.0)
    )

    # sort
    ranked = bid_df.sort_values(
        by="score",
        ascending=False
    )

    print(
        ranked[
            ["bid_id", "score"]
        ]
    )

    # return result
    return jsonify(

        ranked[
            [
                "bid_id",
                "score"
            ]
        ].to_dict(orient="records")
    )

@app.route("/generate-team", methods=["POST"])
def generate_team():

    data = request.json

    required_skills = data["required_skills"]

    bids = data["bids"]

    team_size = data["team_size"]

    bid_df = pd.DataFrame(bids)

    # =====================================
    # NORMALIZE SKILLS
    # =====================================

    bid_df["skills_normalized"] = bid_df[
        "skills"
    ].apply(normalize_skills)

    # =====================================
    # PROJECT SKILLS
    # =====================================

    project_skills = set(

        normalize_skills(
            required_skills
        ).split()
    )

    # =====================================
    # ML SCORE
    # =====================================

    freelancer_vectors = tfidf.transform(

        bid_df["skills_normalized"]
    )

    job_vector = tfidf.transform([

        normalize_skills(
            required_skills
        )
    ])

    similarity = cosine_similarity(

        job_vector,
        freelancer_vectors

    ).flatten()

    bid_df["ml_score"] = (

        0.7 * similarity +

        0.2 * (
            bid_df["rating"] / 5.0
        ) +

        0.1 * (
            bid_df["experience"] / 10.0
        )
    )

    # =====================================
    # SORT BY ML SCORE
    # =====================================

    ranked_df = bid_df.sort_values(

        by="ml_score",
        ascending=False

    ).reset_index(drop=True)

    print("\n==============================")
    print("AI SKILL MATCH ORDER")
    print("==============================")

    print(
        ranked_df[
            ["bid_id", "ml_score"]
        ]
    )

    # =====================================
    # TEAM TYPES
    # =====================================

    team_modes = [

        "BEST_MATCH",

        "DIVERSE",

        "EXPERIENCE"
    ]

    all_teams = []

    # =====================================
    # CREATE MULTIPLE TEAMS
    # =====================================

    for mode in team_modes:

        selected_team = []

        covered_skills = set()

        remaining = ranked_df.copy()

        # =====================================
        # SELECT FIRST MEMBER
        # =====================================

        if mode == "BEST_MATCH":

            starter = ranked_df.iloc[0]

        elif mode == "DIVERSE":

            best_unique = -1

            starter = ranked_df.iloc[0]

            for _, row in ranked_df.iterrows():

                skills = set(

                    row[
                        "skills_normalized"
                    ].split()
                )

                unique_count = len(skills)

                if unique_count > best_unique:

                    best_unique = unique_count

                    starter = row

        else:

            starter = ranked_df.sort_values(

                by="experience",
                ascending=False

            ).iloc[0]

        # =====================================
        # ADD STARTER
        # =====================================

        selected_team.append({

            "bid_id": int(
                starter["bid_id"]
            ),

            "score": float(
                starter["ml_score"]
            ),

            "skills": starter["skills"]
        })

        starter_skills = set(

            starter[
                "skills_normalized"
            ].split()
        )

        covered_skills.update(
            starter_skills
        )

        remaining = remaining[
            remaining["bid_id"] !=
            starter["bid_id"]
        ]

        # =====================================
        # BUILD TEAM — FIXED
        # =====================================

        while (

            len(selected_team)
            < team_size

            and

            len(remaining) > 0
        ):

            best_member = None

            best_final_score = -999

            best_index = None

            # =====================================
            # URGENCY: how many project skills
            # are still uncovered right now
            # =====================================

            missing_skills = (
                project_skills - covered_skills
            )

            urgency = (
                len(missing_skills)
                / max(len(project_skills), 1)
            )

            for index, row in remaining.iterrows():

                member_skills = set(

                    row[
                        "skills_normalized"
                    ].split()
                )

                # =====================================
                # NEW SKILLS THIS PERSON COVERS
                # =====================================

                new_coverage = (
                    member_skills & missing_skills
                )

                new_coverage_score = (
                    len(new_coverage) * 15
                )

                # =====================================
                # OVERLAP PENALTY
                # =====================================

                overlap = len(

                    member_skills
                    &
                    covered_skills
                )

                overlap_penalty = (
                    overlap * 4
                )

                # =====================================
                # DYNAMIC WEIGHTING
                # high urgency  → coverage dominates
                # low urgency   → ml_score dominates
                # =====================================

                coverage_component = (
                    urgency * new_coverage_score
                )

                ml_component = (
                    (1.0 - urgency)
                    * (row["ml_score"] * 20)
                )

                # =====================================
                # MODE TIEBREAKER
                # =====================================

                if mode == "BEST_MATCH":

                    tiebreaker = (
                        row["ml_score"] * 5
                    )

                elif mode == "DIVERSE":

                    unique_new = len(
                        member_skills - covered_skills
                    )

                    tiebreaker = unique_new * 6

                else:

                    tiebreaker = (
                        row["experience"] * 3
                    )

                # =====================================
                # FINAL SCORE
                # =====================================

                final_score = (

                    coverage_component +

                    ml_component +

                    tiebreaker -

                    overlap_penalty
                )

                # =====================================
                # SELECT BEST CONTRIBUTOR
                # =====================================

                if final_score > best_final_score:

                    best_final_score = (
                        final_score
                    )

                    best_member = row

                    best_index = index

            # =====================================
            # ADD MEMBER
            # =====================================

            selected_team.append({

                "bid_id": int(
                    best_member["bid_id"]
                ),

                "score": float(
                    best_final_score
                ),

                "skills": best_member["skills"]
            })

            # =====================================
            # UPDATE COVERED SKILLS
            # =====================================

            covered_skills.update(

                best_member[
                    "skills_normalized"
                ].split()
            )

            # =====================================
            # REMOVE MEMBER
            # =====================================

            remaining = remaining.drop(
                best_index
            )

        # =====================================
        # TEAM NAME
        # =====================================

        if mode == "BEST_MATCH":

            team_name = "Best Match Team"

        elif mode == "DIVERSE":

            team_name = "Diverse Skills Team"

        else:

            team_name = "Experience Team"

        # =====================================
        # ADD TEAM
        # =====================================

        all_teams.append({

            "team_name": team_name,

            "members": selected_team
        })

        print("\n==============================")
        print(team_name)
        print("==============================")

        for member in selected_team:

            print(
                member["bid_id"],
                member["skills"]
            )

    return jsonify(all_teams)

# =====================================================
# START SERVER
# =====================================================

if __name__ == "__main__":

    app.run(
        debug=True,
        host="0.0.0.0",
        port=5000
    )