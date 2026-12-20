"""Generate a SYNTHETIC LinkedIn-style export, job descriptions and relevance labels (seeded)."""
import csv
import json
import math
import random
from pathlib import Path

from referral_copilot.ingest import make_id

R = random.Random(7)
OUT = Path(__file__).resolve().parents[1]
SAMPLE, EVALS = OUT / "data" / "sample", OUT / "evals"

ARCH = {
    "data_engineer": (["Data Engineer", "Analytics Engineer", "ETL Developer"],
                      ["python", "sql", "snowflake", "airflow", "dbt", "pyspark", "aws", "etl", "kafka", "databricks", "terraform"]),
    "ml_engineer": (["ML Engineer", "Machine Learning Engineer", "Data Scientist"],
                    ["python", "pytorch", "machine learning", "mlflow", "docker", "aws", "nlp", "llm", "rag", "kubernetes", "scikit-learn"]),
    "backend_engineer": (["Backend Engineer", "Java Developer", "Software Engineer II"],
                         ["java", "spring boot", "postgresql", "redis", "docker", "kubernetes", "rest apis", "kafka", "aws", "golang", "mongodb"]),
    "frontend_engineer": (["Frontend Engineer", "UI Developer", "Web Developer"],
                          ["react", "typescript", "javascript", "html", "css", "graphql", "node.js"]),
    "devops_engineer": (["DevOps Engineer", "Site Reliability Engineer", "Platform Engineer"],
                        ["kubernetes", "docker", "terraform", "aws", "ci/cd", "ansible", "prometheus", "grafana", "linux", "python"]),
    "data_analyst": (["Data Analyst", "BI Analyst", "Business Analyst"],
                     ["sql", "excel", "tableau", "power bi", "python"]),
}
ADJ_ARCH = {
    "data_engineer": {"data_analyst", "ml_engineer", "backend_engineer"}, "ml_engineer": {"data_engineer"},
    "backend_engineer": {"devops_engineer", "data_engineer"}, "frontend_engineer": {"backend_engineer"},
    "devops_engineer": {"backend_engineer", "data_engineer"}, "data_analyst": {"data_engineer"},
}
OTHER_TITLES = ["HR Manager", "Sales Executive", "Talent Acquisition Specialist", "Product Manager",
                "Operations Manager", "Marketing Manager"]
GENERIC_TITLES = ["Software Engineer", "Technology Consultant", "Member of Technical Staff"]
VARIANTS = {"kubernetes": ["Kubernetes", "K8s"], "postgresql": ["PostgreSQL", "Postgres"],
            "pyspark": ["PySpark", "Spark"], "javascript": ["JavaScript", "JS"], "react": ["React", "ReactJS"],
            "node.js": ["Node.js", "NodeJS"], "machine learning": ["Machine Learning", "ML"],
            "power bi": ["Power BI", "PowerBI"], "scikit-learn": ["scikit-learn", "sklearn"],
            "ci/cd": ["CI/CD", "Jenkins", "GitHub Actions"], "aws": ["AWS"], "sql": ["SQL"], "nlp": ["NLP"],
            "llm": ["LLMs"], "rag": ["RAG"], "etl": ["ETL"], "dbt": ["dbt"], "html": ["HTML"], "css": ["CSS"],
            "rest apis": ["REST APIs"], "spring boot": ["Spring Boot"], "mlflow": ["MLflow"], "graphql": ["GraphQL"]}
COMPANIES = ["Acme Corp", "Globex", "Initech", "Umbrella Tech", "Soylent Systems", "Hooli", "Stark Industries",
             "Wayne Enterprises", "Wonka Labs", "Cyberdyne", "Vandelay Industries", "Massive Dynamic"]
CITIES = ["Pune", "Bengaluru", "Mumbai", "Hyderabad", "Gurugram", "Chennai"]
FIRST = ["Aarav", "Diya", "Rohan", "Ananya", "Karan", "Isha", "Vikram", "Meera", "Arjun", "Sneha", "Neil", "Priya",
         "Rahul", "Kavya", "Sameer", "Tanvi", "Aditya", "Nisha", "Dev", "Riya", "Yash", "Pooja", "Kabir", "Anika", "Om"]
LAST = ["Sharma", "Verma", "Iyer", "Nair", "Gupta", "Mehta", "Rao", "Kulkarni", "Singh", "Joshi", "Patel", "Reddy",
        "Das", "Bose", "Menon", "Kapoor", "Desai", "Pillai", "Saxena", "Bhatt", "Chopra", "Malhotra", "Jain", "Sen", "Khan"]

JDS = [
    dict(file="data_engineer_senior.txt", arch="data_engineer", title="Senior Data Engineer", company="Northwind Analytics",
         location="Pune", years=5, required=["python", "sql", "snowflake", "airflow", "dbt"], preferred=["kafka", "terraform"]),
    dict(file="ml_engineer.txt", arch="ml_engineer", title="Machine Learning Engineer", company="Contoso AI",
         location="Bengaluru", years=3, required=["python", "pytorch", "machine learning", "mlflow", "docker"], preferred=["llm", "rag"]),
    dict(file="backend_engineer.txt", arch="backend_engineer", title="Senior Backend Engineer", company="Fabrikam Pay",
         location="Mumbai", years=6, required=["java", "spring boot", "postgresql", "kafka", "kubernetes"], preferred=["redis", "aws"]),
    dict(file="frontend_engineer.txt", arch="frontend_engineer", title="Frontend Engineer", company="Tailspin Labs",
         location="Hyderabad", years=3, required=["react", "typescript", "javascript", "html", "css"], preferred=["graphql", "node.js"]),
    dict(file="devops_engineer.txt", arch="devops_engineer", title="Platform Engineer", company="Adatum Cloud",
         location="Gurugram", years=4, required=["kubernetes", "terraform", "aws", "ci/cd", "docker"], preferred=["prometheus", "grafana"]),
    dict(file="data_analyst.txt", arch="data_analyst", title="Data Analyst", company="Litware Retail",
         location="Chennai", years=2, required=["sql", "excel", "tableau", "python"], preferred=["power bi"]),
]


def variant(skill):
    return R.choice(VARIANTS.get(skill, [skill]))


def jd_text(j):
    fmt = lambda xs: "\n".join(f"- {variant(s)}" for s in xs)
    return (f"{j['title']}\nCompany: {j['company']}\nLocation: {j['location']}\n\n"
            f"We are looking for a {j['title']} with {j['years']}+ years of experience to join our team.\n\n"
            f"Requirements:\n{fmt(j['required'])}\n\nNice to have:\n{fmt(j['preferred'])}\n")


def make_candidate(i):
    first, last = R.choice(FIRST), R.choice(LAST)
    name, company = f"{first} {last}", R.choice(COMPANIES)
    url = f"https://www.linkedin.com/in/{first.lower()}-{last.lower()}-{i}"
    if R.random() < 0.15:
        return dict(arch="other", true=set(R.sample(["excel", "sql", "tableau"], R.randint(0, 2))),
                    first=first, last=last, url=url, company=company, position=R.choice(OTHER_TITLES),
                    skills="", location=R.choice(CITIES), notes="")
    arch = R.choice(list(ARCH))
    titles, pool = ARCH[arch]
    true = set(R.sample(pool, R.randint(4, min(8, len(pool)))))
    if R.random() < 0.3:
        other = R.choice(sorted(ADJ_ARCH[arch]))
        true.add(R.choice(ARCH[other][1]))
    prefix = R.choices(["", "Senior ", "Lead ", "Junior "], [4, 3, 1, 2])[0]
    base = R.choice(titles) if R.random() < 0.65 else R.choice(GENERIC_TITLES)
    listed = ", ".join(variant(s) for s in sorted(true) if R.random() < 0.6) if R.random() < 0.6 else ""
    notes = ""
    if R.random() < 0.35:
        picks = R.sample(sorted(true), min(2, len(true)))
        notes = f"Worked on {' and '.join(variant(s) for s in picks)} projects at {company}."
        if R.random() < 0.5:
            notes += " Mentors junior engineers."
    return dict(arch=arch, true=true, first=first, last=last, url=url, company=company,
                position=prefix + base, skills=listed, location=R.choice(CITIES) if R.random() < 0.9 else "",
                notes=notes)


def grade(jd, c):
    if c["arch"] == "other":
        return 0
    core = set(jd["required"])
    have = len(c["true"] & core)
    if c["arch"] == jd["arch"]:
        return 3 if have >= math.ceil(0.6 * len(core)) else 2
    if c["arch"] in ADJ_ARCH[jd["arch"]] and have >= math.ceil(0.5 * len(core)):
        return 1
    return 0


def main(n=200):
    (SAMPLE / "jds").mkdir(parents=True, exist_ok=True)
    EVALS.mkdir(exist_ok=True)
    cands = [make_candidate(i) for i in range(n)]
    preamble = ['Notes:', '"When exporting your connection data, you may notice that some of the email addresses are '
                'missing. You will only see email addresses for connections who have chosen to allow their contacts '
                'to download or export their email addresses."', ""]
    with open(SAMPLE / "connections_sample.csv", "w", newline="") as f:
        f.write("\n".join(preamble) + "\n")
        w = csv.writer(f)
        w.writerow(["First Name", "Last Name", "URL", "Email Address", "Company", "Position", "Connected On",
                    "Skills", "Location", "Notes"])
        for c in cands:
            w.writerow([c["first"], c["last"], c["url"], "", c["company"], c["position"],
                        f"{R.randint(1, 28):02d} {R.choice(['Jan', 'Mar', 'Jun', 'Sep', 'Nov'])} {R.randint(2018, 2025)}",
                        c["skills"], c["location"], c["notes"]])
    labels = {}
    for j in JDS:
        (SAMPLE / "jds" / j["file"]).write_text(jd_text(j))
        labels[j["file"]] = {make_id(c["url"], f"{c['first']} {c['last']}", c["company"]): g
                             for c in cands if (g := grade(j, c)) > 0}
    (EVALS / "labels.json").write_text(json.dumps(labels, indent=1))
    print(f"{n} candidates, {len(JDS)} JDs; relevant per JD:",
          {k: sum(v >= 2 for v in d.values()) for k, d in labels.items()})


if __name__ == "__main__":
    main()
