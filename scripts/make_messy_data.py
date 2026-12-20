"""Turn the clean synthetic connections into two realistically MESSY exports (seeded).

export_2025_01.csv  enriched columns + duplicates, blank names, bad URLs/emails/dates, casing, company variants
export_2025_06.csv  later plain-LinkedIn export (no Skills/Location/Notes), promotions, new people, overlap
"""
import csv
import random
from pathlib import Path

from referral_copilot.ingest import parse_connections

R = random.Random(11)
ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample"
OUT = SAMPLE / "exports"
PRE = ['Notes:', '"When exporting your connection data, you may notice that some of the email addresses are missing."', ""]
FULL = ["First Name", "Last Name", "URL", "Email Address", "Company", "Position", "Connected On",
        "Skills", "Location", "Notes"]
PLAIN = FULL[:7]
NEW_PEOPLE = [("Zoya", "Ahmed", "Data Engineer", "Hooli"), ("Tarun", "Ghosh", "Backend Engineer", "Initech"),
              ("Leela", "Pai", "ML Engineer", "Globex"), ("Ishaan", "Rana", "DevOps Engineer", "Acme Corp"),
              ("Mitali", "Roy", "Frontend Engineer", "Wonka Labs"), ("Varun", "Sethi", "Data Analyst", "Stark Industries"),
              ("Anjali", "Dutta", "Senior Data Engineer", "Cyberdyne"), ("Harsh", "Vora", "Platform Engineer", "Hooli"),
              ("Nandini", "Shah", "Data Scientist", "Initech"), ("Siddharth", "Roy", "Java Developer", "Globex"),
              ("Pallavi", "Kohli", "Business Analyst", "Hooli"), ("Rudra", "Banerjee", "SRE", "Wayne Enterprises")]


def write(path, rows, cols, extra=None):
    cols = cols + (extra or [])
    with open(path, "w", newline="") as f:
        f.write("\n".join(PRE) + "\n")
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = parse_connections((SAMPLE / "connections_sample.csv").read_text()).to_dict("records")

    jan = [dict(r) for r in rows[:150]]
    pick = lambda n: R.sample(range(len(jan)), n)
    for i in pick(10):                                   # company-name variants
        c = jan[i]["Company"]
        jan[i]["Company"] = R.choice([c + ".", c.upper(), c.replace("Corp", "Corporation")])
    for i in pick(6):                                    # casing / whitespace
        n = f"{jan[i]['First Name']} {jan[i]['Last Name']}"
        jan[i]["First Name"], jan[i]["Last Name"] = f"  {n.upper()} ", ""
    for i in pick(3):
        jan[i]["Email Address"] = "not-an-email"
    for i in pick(3):
        jan[i]["Connected On"] = "31/02/2024"
    for i in pick(3):                                    # URL without scheme -> rejected
        jan[i]["URL"] = jan[i]["URL"].replace("https://", "")
    for i in pick(3):                                    # blank name -> rejected
        jan[i]["First Name"] = jan[i]["Last Name"] = ""
    for i in pick(4):                                    # duplicates (trailing slash + company variant)
        d = dict(jan[i])
        d["URL"] += "/"
        d["Company"] = d["Company"].upper()
        jan.append(d)
    for r in jan:
        r["Unknown Extra"] = ""
    write(OUT / "export_2025_01.csv", jan, FULL, ["Unknown Extra"])

    jun = [dict(r) for r in rows[100:200]]
    promoted = 0
    for r in jun:
        if promoted < 8 and not r["Position"].startswith(("Senior", "Lead")) and "Manager" not in r["Position"]:
            r["Position"] = "Senior " + r["Position"]
            promoted += 1
    for k, (f, l, pos, comp) in enumerate(NEW_PEOPLE):
        jun.append({"First Name": f, "Last Name": l, "Company": comp, "Position": pos, "Email Address": "",
                    "URL": f"https://www.linkedin.com/in/{f.lower()}-{l.lower()}-new{k}",
                    "Connected On": f"{R.randint(1, 28):02d} May 2025"})
    jun.append({"First Name": "", "Last Name": "", "URL": "https://www.linkedin.com/in/ghost", "Company": "X",
                "Position": "Y", "Connected On": ""})
    write(OUT / "export_2025_06.csv", jun, PLAIN)
    print(f"export_2025_01.csv: {len(jan)} rows | export_2025_06.csv: {len(jun)} rows")


if __name__ == "__main__":
    main()
