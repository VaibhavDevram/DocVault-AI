import pandas as pd

df = pd.read_csv("universities_india_25.csv")
df = df.sort_values(by=["Total_Score_100", "AI_Readiness_Score_25"], ascending=False).reset_index(drop=True)
df["Rank"] = df.index + 1

df.to_csv("universities_india_25.csv", index=False)
df.to_excel("universities_india_25.xlsx", index=False)

top5 = df.head(5)
lines = [
    "# Part C: 25 Private Universities in India — AI-Enabled Campus Fit",
    "",
    "All data below is compiled from **public sources only** (official university websites, NIRF 2024 public rankings, NAAC public grades, and UGC public lists).",
    "",
    "## Scoring Rubric (Total = 100 points)",
    "",
    "1. **AI Readiness (25 pts):** Presence of dedicated AI/ML, Data Science, or Computer Science programs, labs, or Centres of Excellence visible on public pages.",
    "2. **Industry Connect (20 pts):** Publicly visible corporate-sponsored labs, placement strength, and proximity to major tech/hiring hubs.",
    "3. **Scale Potential (20 pts):** Approximate undergraduate CS/AI student strength and multi-campus footprint (higher intake = better unit economics for AI exams, interviews, and virtual labs).",
    "4. **Innovation Ecosystem (20 pts):** Research groups, startup/incubation culture, and multidisciplinary AI adoption potential.",
    "5. **Accreditation & Brand Credibility (15 pts derived in total score):** Reflects NAAC grade (A++ / A+) and NIRF Engineering ranking band.",
    "",
    "## Why the Top 5 Are at the Top",
    "",
]
for _, row in top5.iterrows():
    lines.append(
        f"- **#{row['Rank']} {row['University']} ({row['City']}, {row['State']}) — {row['Total_Score_100']}/100:** "
        f"{row['Public_Data_Fit_Notes']} (NAAC: {row['NAAC_Grade']}, NIRF: {row['NIRF_2024_Rank_Band']}, "
        f"Approx CS/AI strength: ~{row['Approx_UG_CS_AI_Strength']})."
    )

cols = [
    "Rank",
    "University",
    "City",
    "State",
    "NAAC_Grade",
    "NIRF_2024_Rank_Band",
    "Approx_UG_CS_AI_Strength",
    "AI_Readiness_Score_25",
    "Industry_Connect_Score_20",
    "Scale_Potential_Score_20",
    "Innovation_Ecosystem_Score_20",
    "Total_Score_100",
]

def df_to_md(frame, columns):
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = ["| " + " | ".join(str(row[c]) for c in columns) + " |" for _, row in frame.iterrows()]
    return "\n".join([header, sep] + body)

lines.extend([
    "",
    "## Full Scored List (25 Private Universities)",
    "",
    df_to_md(df, cols),
    "",
])

with open("UNIVERSITY_SCORING_REPORT.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print(f"Generated universities_india_25.xlsx and UNIVERSITY_SCORING_REPORT.md ({len(df)} universities).")
