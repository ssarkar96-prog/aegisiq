"""IPL catalog: canonical team and venue names, aliases, and player full names / nicknames.

Cricsheet writes players with initials ("V Kohli", "RG Sharma"). People type "Virat Kohli",
"Rohit" or "Hitman", so ``PLAYER_FULL_NAMES`` and ``PLAYER_NICKNAMES`` map common forms to
Cricsheet names. Names not listed here still resolve by unique surname at runtime
(see ``agents/nlu.py``).
"""

from __future__ import annotations

LEAGUE = "IPL"
DATA_SOURCE = "Cricsheet (cricsheet.org), ODC Attribution License"

# Franchise → current name. Historical names are folded into the current franchise.
TEAM_RENAMES = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
}

TEAMS = [
    "Chennai Super Kings", "Mumbai Indians", "Royal Challengers Bengaluru", "Kolkata Knight Riders",
    "Sunrisers Hyderabad", "Delhi Capitals", "Punjab Kings", "Rajasthan Royals", "Lucknow Super Giants",
    "Gujarat Titans", "Deccan Chargers", "Gujarat Lions", "Pune Warriors", "Rising Pune Supergiant",
    "Kochi Tuskers Kerala",
]

TEAM_ALIASES = {
    "csk": "Chennai Super Kings", "chennai": "Chennai Super Kings", "super kings": "Chennai Super Kings",
    "mi": "Mumbai Indians", "mumbai": "Mumbai Indians",
    "rcb": "Royal Challengers Bengaluru", "bangalore": "Royal Challengers Bengaluru",
    "bengaluru": "Royal Challengers Bengaluru", "royal challengers": "Royal Challengers Bengaluru",
    "royal challengers bangalore": "Royal Challengers Bengaluru",
    "kkr": "Kolkata Knight Riders", "kolkata": "Kolkata Knight Riders", "knight riders": "Kolkata Knight Riders",
    "srh": "Sunrisers Hyderabad", "sunrisers": "Sunrisers Hyderabad", "hyderabad": "Sunrisers Hyderabad",
    "dc": "Delhi Capitals", "delhi": "Delhi Capitals", "delhi daredevils": "Delhi Capitals",
    "daredevils": "Delhi Capitals", "dd": "Delhi Capitals",
    "pbks": "Punjab Kings", "punjab": "Punjab Kings", "kxip": "Punjab Kings", "kings xi punjab": "Punjab Kings",
    "kings xi": "Punjab Kings",
    "rr": "Rajasthan Royals", "rajasthan": "Rajasthan Royals",
    "lsg": "Lucknow Super Giants", "lucknow": "Lucknow Super Giants",
    "gt": "Gujarat Titans", "gujarat": "Gujarat Titans", "titans": "Gujarat Titans",
    "deccan": "Deccan Chargers", "gujarat lions": "Gujarat Lions", "pune warriors": "Pune Warriors",
    "rising pune": "Rising Pune Supergiant", "rps": "Rising Pune Supergiant",
    "rising pune supergiants": "Rising Pune Supergiant", "kochi": "Kochi Tuskers Kerala",
}
# Short codes that are ordinary words in lower case must be written in capitals to count.
CASE_SENSITIVE_TEAM_CODES = {"MI": "Mumbai Indians", "DC": "Delhi Capitals", "GT": "Gujarat Titans",
                             "RR": "Rajasthan Royals", "DD": "Delhi Capitals"}
TEAM_SHORT = {
    "Chennai Super Kings": "CSK", "Mumbai Indians": "MI", "Royal Challengers Bengaluru": "RCB",
    "Kolkata Knight Riders": "KKR", "Sunrisers Hyderabad": "SRH", "Delhi Capitals": "DC", "Punjab Kings": "PBKS",
    "Rajasthan Royals": "RR", "Lucknow Super Giants": "LSG", "Gujarat Titans": "GT", "Deccan Chargers": "DCG",
    "Gujarat Lions": "GL", "Pune Warriors": "PWI", "Rising Pune Supergiant": "RPS", "Kochi Tuskers Kerala": "KTK",
}

# Cricsheet venue strings vary ("M Chinnaswamy Stadium, Bangalore" / ", Bengaluru"; Kotla was renamed).
VENUE_CANON = {
    "Wankhede Stadium": "Wankhede Stadium, Mumbai",
    "Eden Gardens": "Eden Gardens, Kolkata",
    "MA Chidambaram Stadium": "MA Chidambaram Stadium (Chepauk), Chennai",
    "Rajiv Gandhi International Stadium": "Rajiv Gandhi International Stadium, Hyderabad",
    "Feroz Shah Kotla": "Arun Jaitley Stadium (Feroz Shah Kotla), Delhi",
    "Arun Jaitley Stadium": "Arun Jaitley Stadium (Feroz Shah Kotla), Delhi",
    "Sawai Mansingh Stadium": "Sawai Mansingh Stadium, Jaipur",
    "M Chinnaswamy Stadium": "M Chinnaswamy Stadium, Bengaluru",
    "M.Chinnaswamy Stadium": "M Chinnaswamy Stadium, Bengaluru",
    "Narendra Modi Stadium": "Narendra Modi Stadium (Motera), Ahmedabad",
    "Sardar Patel Stadium": "Narendra Modi Stadium (Motera), Ahmedabad",
    "Punjab Cricket Association Stadium": "PCA Stadium, Mohali",
    "Punjab Cricket Association IS Bindra Stadium": "PCA Stadium, Mohali",
    "Dubai International Cricket Stadium": "Dubai International Cricket Stadium, Dubai",
    "Sheikh Zayed Stadium": "Sheikh Zayed Stadium, Abu Dhabi",
    "Zayed Cricket Stadium": "Sheikh Zayed Stadium, Abu Dhabi",
    "Sharjah Cricket Stadium": "Sharjah Cricket Stadium, Sharjah",
    "Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium": "Ekana Stadium, Lucknow",
    "Maharashtra Cricket Association Stadium": "MCA Stadium, Pune",
    "Dr DY Patil Sports Academy": "DY Patil Stadium, Navi Mumbai",
    "Brabourne Stadium": "Brabourne Stadium, Mumbai",
}
VENUE_ALIASES = {
    "wankhede": "Wankhede Stadium, Mumbai", "eden gardens": "Eden Gardens, Kolkata", "eden": "Eden Gardens, Kolkata",
    "chepauk": "MA Chidambaram Stadium (Chepauk), Chennai",
    "chidambaram": "MA Chidambaram Stadium (Chepauk), Chennai",
    "chinnaswamy": "M Chinnaswamy Stadium, Bengaluru", "kotla": "Arun Jaitley Stadium (Feroz Shah Kotla), Delhi",
    "feroz shah kotla": "Arun Jaitley Stadium (Feroz Shah Kotla), Delhi",
    "arun jaitley": "Arun Jaitley Stadium (Feroz Shah Kotla), Delhi",
    "uppal": "Rajiv Gandhi International Stadium, Hyderabad",
    "rajiv gandhi stadium": "Rajiv Gandhi International Stadium, Hyderabad",
    "sawai mansingh": "Sawai Mansingh Stadium, Jaipur", "narendra modi stadium": "Narendra Modi Stadium (Motera), Ahmedabad",
    "motera": "Narendra Modi Stadium (Motera), Ahmedabad", "mohali": "PCA Stadium, Mohali",
    "ekana": "Ekana Stadium, Lucknow", "brabourne": "Brabourne Stadium, Mumbai",
    "dy patil": "DY Patil Stadium, Navi Mumbai", "sharjah": "Sharjah Cricket Stadium, Sharjah",
    "dubai": "Dubai International Cricket Stadium, Dubai", "abu dhabi": "Sheikh Zayed Stadium, Abu Dhabi",
}

# Full name → Cricsheet name (only entries whose Cricsheet name exists in the data are used).
PLAYER_FULL_NAMES = {
    "Virat Kohli": "V Kohli", "Rohit Sharma": "RG Sharma", "Shikhar Dhawan": "S Dhawan",
    "David Warner": "DA Warner", "Ajinkya Rahane": "AM Rahane", "KL Rahul": "KL Rahul", "Lokesh Rahul": "KL Rahul",
    "Suresh Raina": "SK Raina", "MS Dhoni": "MS Dhoni", "Mahendra Singh Dhoni": "MS Dhoni",
    "Robin Uthappa": "RV Uthappa", "Sanju Samson": "SV Samson", "Dinesh Karthik": "KD Karthik",
    "Faf du Plessis": "F du Plessis", "Gautam Gambhir": "G Gambhir", "Chris Gayle": "CH Gayle",
    "Ambati Rayudu": "AT Rayudu", "AB de Villiers": "AB de Villiers", "Manish Pandey": "MK Pandey",
    "Shubman Gill": "Shubman Gill", "Shreyas Iyer": "SS Iyer", "Jos Buttler": "JC Buttler",
    "Suryakumar Yadav": "SA Yadav", "Shane Watson": "SR Watson", "Ravindra Jadeja": "RA Jadeja",
    "Rishabh Pant": "RR Pant", "Quinton de Kock": "Q de Kock", "Ishan Kishan": "Ishan Kishan",
    "Kieron Pollard": "KA Pollard", "Parthiv Patel": "PA Patel", "David Miller": "DA Miller",
    "Wriddhiman Saha": "WP Saha", "Yusuf Pathan": "YK Pathan", "Irfan Pathan": "IK Pathan",
    "Nitish Rana": "N Rana", "Jacques Kallis": "JH Kallis", "Brendon McCullum": "BB McCullum",
    "Murali Vijay": "M Vijay", "Yuvraj Singh": "Yuvraj Singh", "Ruturaj Gaikwad": "RD Gaikwad",
    "Mayank Agarwal": "MA Agarwal", "Hardik Pandya": "HH Pandya", "Krunal Pandya": "KH Pandya",
    "Sachin Tendulkar": "SR Tendulkar", "Jasprit Bumrah": "JJ Bumrah", "Yuzvendra Chahal": "YS Chahal",
    "Bhuvneshwar Kumar": "B Kumar", "Sunil Narine": "SP Narine", "Ravichandran Ashwin": "R Ashwin",
    "Dwayne Bravo": "DJ Bravo", "Lasith Malinga": "SL Malinga", "Amit Mishra": "A Mishra",
    "Piyush Chawla": "PP Chawla", "Harbhajan Singh": "Harbhajan Singh", "Rashid Khan": "Rashid Khan",
    "Umesh Yadav": "UT Yadav", "Mohammed Shami": "Mohammed Shami", "Mohammed Siraj": "Mohammed Siraj",
    "Trent Boult": "TA Boult", "Kagiso Rabada": "K Rabada", "Axar Patel": "AR Patel",
    "Kuldeep Yadav": "Kuldeep Yadav", "Arshdeep Singh": "Arshdeep Singh", "Harshal Patel": "HV Patel",
    "Varun Chakravarthy": "CV Varun", "Pat Cummins": "PJ Cummins", "Mitchell Starc": "MA Starc",
    "Deepak Chahar": "DL Chahar", "Rahul Chahar": "RD Chahar", "Zaheer Khan": "Z Khan",
    "Shardul Thakur": "SN Thakur", "Avesh Khan": "Avesh Khan", "T Natarajan": "T Natarajan",
    "Andre Russell": "AD Russell", "Glenn Maxwell": "GJ Maxwell", "Nicholas Pooran": "N Pooran",
    "Heinrich Klaasen": "H Klaasen", "Travis Head": "TM Head", "Abhishek Sharma": "Abhishek Sharma",
    "Yashasvi Jaiswal": "YBK Jaiswal", "Tilak Varma": "Tilak Varma", "Rinku Singh": "RK Singh",
    "Shivam Dube": "S Dube", "Riyan Parag": "R Parag", "Marcus Stoinis": "MP Stoinis", "Phil Salt": "PD Salt",
    "Venkatesh Iyer": "VR Iyer", "Rahul Tewatia": "R Tewatia", "Washington Sundar": "Washington Sundar",
    "Matheesha Pathirana": "M Pathirana", "Prithvi Shaw": "PP Shaw", "Devon Conway": "DP Conway",
    "Aiden Markram": "AK Markram", "Kane Williamson": "KS Williamson", "Steve Smith": "SPD Smith",
    "Ben Stokes": "BA Stokes", "Jonny Bairstow": "JM Bairstow", "Liam Livingstone": "LS Livingstone",
    "Shaun Marsh": "SE Marsh", "Matthew Hayden": "ML Hayden", "Adam Gilchrist": "AC Gilchrist",
    "Virender Sehwag": "V Sehwag", "Sourav Ganguly": "SC Ganguly", "Rahul Dravid": "R Dravid",
    "Anil Kumble": "A Kumble", "Shane Warne": "SK Warne", "Dale Steyn": "DW Steyn", "Morne Morkel": "M Morkel",
    "Mohit Sharma": "MM Sharma", "Sandeep Sharma": "Sandeep Sharma", "Ishant Sharma": "I Sharma",
    "Imran Tahir": "Imran Tahir", "Sam Curran": "SM Curran", "Jaydev Unadkat": "JD Unadkat",
    "Ravi Bishnoi": "Ravi Bishnoi", "Prasidh Krishna": "M Prasidh Krishna", "Khaleel Ahmed": "KK Ahmed",
    "Jofra Archer": "JC Archer", "Chris Morris": "CH Morris", "Ashish Nehra": "A Nehra",
    "Muttiah Muralitharan": "M Muralitharan", "Pragyan Ojha": "PP Ojha", "Vinay Kumar": "R Vinay Kumar",
    "Dhawal Kulkarni": "DS Kulkarni", "RP Singh": "RP Singh", "Praveen Kumar": "P Kumar",
    "Karn Sharma": "KV Sharma", "Ashok Dinda": "AB Dinda", "Lakshmipathy Balaji": "L Balaji",
    "Kevin Pietersen": "KP Pietersen", "Michael Hussey": "MEK Hussey", "Mike Hussey": "MEK Hussey",
    "Ricky Ponting": "RT Ponting", "Kumar Sangakkara": "KC Sangakkara", "Mahela Jayawardene": "DPMD Jayawardene",
    "Sanath Jayasuriya": "ST Jayasuriya", "Herschelle Gibbs": "HH Gibbs", "Andrew Symonds": "A Symonds",
    "Angelo Mathews": "AD Mathews", "Moeen Ali": "MM Ali", "Prabhsimran Singh": "P Simran Singh",
    "Sai Sudharsan": "B Sai Sudharsan", "Jake Fraser-McGurk": "J Fraser-McGurk", "Rajat Patidar": "RM Patidar",
    "Will Jacks": "WG Jacks", "Mitchell Marsh": "MR Marsh", "Rachin Ravindra": "R Ravindra",
    "Vaibhav Suryavanshi": "V Suryavanshi", "Priyansh Arya": "Priyansh Arya", "Nehal Wadhera": "N Wadhera",
    "Dhruv Jurel": "Dhruv Jurel", "Josh Hazlewood": "JR Hazlewood", "Noor Ahmad": "Noor Ahmad",
    "Kamindu Mendis": "K Mendis", "Harpreet Brar": "Harpreet Brar", "Mukesh Kumar": "Mukesh Kumar",
    "Umran Malik": "Umran Malik", "Wanindu Hasaranga": "PWH de Silva", "Lockie Ferguson": "LH Ferguson",
    # full names for players Cricsheet lists by initials (shown on season pages and in answers)
    "Deepak Hooda": "DJ Hooda", "Naman Ojha": "NV Ojha", "Rahul Tripathi": "RA Tripathi",
    "Manoj Tiwary": "MK Tiwary", "Kedar Jadhav": "KM Jadhav", "Rajat Bhatia": "R Bhatia",
    "Stuart Binny": "STR Binny", "Subramaniam Badrinath": "S Badrinath", "Shimron Hetmyer": "SO Hetmyer",
    "Aaron Finch": "AJ Finch", "Saurabh Tiwary": "SS Tiwary", "Dwayne Smith": "DR Smith",
    "Devdutt Padikkal": "D Padikkal", "Albie Morkel": "JA Morkel", "Karun Nair": "KK Nair",
    "Eoin Morgan": "EJG Morgan", "Vijay Shankar": "V Shankar", "Siddharth Trivedi": "SK Trivedi",
    "Shahbaz Nadeem": "S Nadeem", "Jitesh Sharma": "JM Sharma", "Ayush Badoni": "A Badoni",
    "Brad Hodge": "BJ Hodge", "Tim David": "TH David", "Venugopal Rao": "Y Venugopal Rao",
    "David Hussey": "DJ Hussey", "Shahrukh Khan": "M Shahrukh Khan", "Munaf Patel": "MM Patel",
    "Moises Henriques": "MC Henriques", "Abhishek Nayar": "AM Nayar", "James Faulkner": "JP Faulkner",
    "Shadab Jakati": "SB Jakati", "Sarfaraz Khan": "SN Khan", "Jason Holder": "JO Holder",
    "Murali Kartik": "M Kartik", "Manan Vohra": "M Vohra", "Mitchell McClenaghan": "MJ McClenaghan",
    "Ross Taylor": "LRPL Taylor", "Mithun Manhas": "M Manhas", "Siddarth Kaul": "S Kaul",
    "Mitchell Johnson": "MG Johnson", "Tim Southee": "TG Southee", "Tushar Deshpande": "TU Deshpande",
    "Shreyas Gopal": "S Gopal", "Varun Aaron": "VR Aaron", "Tillakaratne Dilshan": "TM Dilshan",
    "Pawan Negi": "P Negi", "Anrich Nortje": "A Nortje", "Dan Christian": "DT Christian",
    "Marco Jansen": "M Jansen", "Cameron White": "CL White", "Laxmi Ratan Shukla": "LR Shukla",
    "Tristan Stubbs": "T Stubbs", "Murugan Ashwin": "M Ashwin", "Manpreet Gony": "MS Gony",
    "Rahul Sharma": "R Sharma", "Cameron Green": "C Green", "Tirumalasetti Suman": "TL Suman",
    "Vaibhav Arora": "VG Arora", "Ajit Agarkar": "AB Agarkar", "Chris Lynn": "CA Lynn",
    "Pradeep Sangwan": "PJ Sangwan", "George Bailey": "GJ Bailey", "Mayank Markande": "M Markande",
    "Mahipal Lomror": "MK Lomror", "Manvinder Bisla": "MS Bisla", "Nathan Coulter-Nile": "NM Coulter-Nile",
    "Rishi Dhawan": "R Dhawan", "Rovman Powell": "R Powell", "Brett Lee": "B Lee",
    "Maheesh Theekshana": "M Theekshana", "Thisara Perera": "NLTC Perera", "Sreenath Aravind": "S Aravind",
    "Ryan Harris": "RJ Harris", "Krishnappa Gowtham": "K Gowtham", "Angkrish Raghuvanshi": "A Raghuvanshi",
    "Aditya Tare": "AP Tare", "Mitchell Santner": "MJ Santner", "Chris Jordan": "CJ Jordan",
    "Daniel Vettori": "DL Vettori", "Johan Botha": "J Botha", "Rajagopal Sathish": "R Sathish",
    "Parvinder Awana": "P Awana", "Pravin Tambe": "PV Tambe", "Romario Shepherd": "R Shepherd",
    "Wayne Parnell": "WD Parnell", "Dwaraka Ravi Teja": "DB Ravi Teja", "Ashish Reddy": "A Ashish Reddy",
    "Mark Boucher": "MV Boucher", "Sherfane Rutherford": "SE Rutherford", "Shreevats Goswami": "SP Goswami",
    "Andrew Tye": "AJ Tye", "Cheteshwar Pujara": "CA Pujara", "Corey Anderson": "CJ Anderson",
    "Sam Billings": "SW Billings", "Ben Cutting": "BCJ Cutting", "Adam Zampa": "A Zampa",
    "Lendl Simmons": "LMP Simmons", "Shaun Pollock": "SM Pollock", "Ryan Rickelton": "RD Rickelton",
    "Paul Valthaty": "PC Valthaty", "Mayank Yadav": "MP Yadav", "Makhaya Ntini": "M Ntini",
    "Jason Roy": "JJ Roy", "Hashim Amla": "HM Amla", "Hanuma Vihari": "GH Vihari",
    "Graeme Smith": "GC Smith", "Doug Bollinger": "DE Bollinger", "Ben Hilfenhaus": "BW Hilfenhaus",
    "Ankit Rajpoot": "AS Rajpoot", "Simon Katich": "SM Katich", "Shrikant Wagh": "SB Wagh",
    "Swapnil Asnodkar": "SA Asnodkar", "Ravi Bopara": "RS Bopara", "Rilee Rossouw": "RR Rossouw",
    "Richard Levi": "RE Levi", "Sai Kishore": "R Sai Kishore", "Ryan McLaren": "R McLaren",
    "Priyam Garg": "PK Garg", "Paul Collingwood": "PD Collingwood", "Prasanth Parameswaran": "P Parameswaran",
    "Odean Smith": "OF Smith", "Nathan Ellis": "NT Ellis", "Nandre Burger": "N Burger",
    "Marlon Samuels": "MN Samuels", "Michael Lumb": "MJ Lumb", "Farveez Maharoof": "MF Maharoof",
    "Mark Wood": "MA Wood", "Luke Wright": "LJ Wright", "Lungi Ngidi": "L Ngidi",
    "Nuwan Kulasekara": "KMDN Kulasekara", "Keemo Paul": "KMA Paul", "Kevon Cooper": "KK Cooper",
    "Josh Inglis": "JP Inglis", "James Franklin": "JEC Franklin", "Jacob Oram": "JDP Oram",
    "Jesse Ryder": "JD Ryder", "Jacob Duffy": "JA Duffy", "Rusty Theron": "J Theron",
    "Jamie Overton": "J Overton", "Josh Little": "J Little", "Harry Gurney": "HF Gurney",
    "Harry Brook": "HC Brook", "Glenn Phillips": "GD Phillips", "Glenn McGrath": "GD McGrath",
    "Finn Allen": "FH Allen", "Eshan Malinga": "E Malinga", "Evin Lewis": "E Lewis",
    "Digvesh Rathi": "DS Rathi", "Daniel Sams": "DR Sams", "Dirk Nannes": "DP Nannes",
    "Darren Sammy": "DJG Sammy", "Donovan Ferreira": "D Ferreira", "Dewald Brevis": "D Brevis",
    "Dilhara Fernando": "CRD Fernando", "Carlos Brathwaite": "CR Brathwaite", "Cooper Connolly": "C Connolly",
    "Billy Stanlake": "B Stanlake", "Alzarri Joseph": "AS Joseph", "Dimitri Mascarenhas": "AD Mascarenhas",
    "Adam Voges": "AC Voges", "Abhishek Jhunjhunwala": "AA Jhunjhunwala", "Abhinav Manohar": "A Manohar",
    "Ajit Chandila": "A Chandila",
}

PLAYER_NICKNAMES = {
    "thala": "MS Dhoni", "mahi": "MS Dhoni", "captain cool": "MS Dhoni", "dhoni": "MS Dhoni",
    "king kohli": "V Kohli", "chiku": "V Kohli", "hitman": "RG Sharma", "rohit": "RG Sharma",
    "virat": "V Kohli", "sky": "SA Yadav", "abd": "AB de Villiers", "mr 360": "AB de Villiers",
    "universe boss": "CH Gayle", "gabbar": "S Dhawan", "jaddu": "RA Jadeja", "sir jadeja": "RA Jadeja",
    "boom boom": "JJ Bumrah", "bumrah": "JJ Bumrah", "chinna thala": "SK Raina", "mr ipl": "SK Raina",
    "gill": "Shubman Gill", "polly": "KA Pollard", "russell": "AD Russell", "dre russ": "AD Russell",
    "maxi": "GJ Maxwell", "ash": "R Ashwin", "bhuvi": "B Kumar", "chahal": "YS Chahal", "yuzi": "YS Chahal",
    "kuldeep": "Kuldeep Yadav", "siraj": "Mohammed Siraj", "shami": "Mohammed Shami", "pant": "RR Pant",
    "warner": "DA Warner", "buttler": "JC Buttler", "narine": "SP Narine", "gayle": "CH Gayle",
}
# Nicknames AegisIQ can *answer* with ("What's Kohli's nickname?", "Who is Thala?"). Hand-written, not
# part of the Cricsheet data, so answers cite it as its own source.
NICKNAMES_OF = {
    "MS Dhoni": ["Thala", "Mahi", "Captain Cool", "MSD"], "V Kohli": ["King Kohli", "Chiku"],
    "RG Sharma": ["Hitman"], "SA Yadav": ["SKY"], "AB de Villiers": ["ABD", "Mr 360"],
    "CH Gayle": ["Universe Boss"], "S Dhawan": ["Gabbar"], "RA Jadeja": ["Jaddu", "Sir Jadeja"],
    "SK Raina": ["Chinna Thala", "Mr IPL"], "KA Pollard": ["Polly"], "AD Russell": ["Dre Russ"],
    "GJ Maxwell": ["Maxi"], "R Ashwin": ["Ash"], "B Kumar": ["Bhuvi"], "YS Chahal": ["Yuzi"],
    "JJ Bumrah": ["Boom Boom"],
}
NICKNAME_SOURCE = "Nicknames: AegisIQ's own list of well-known player nicknames (not part of the Cricsheet data)"
CASE_SENSITIVE_NICKNAMES = {"SKY": "SA Yadav", "ABD": "AB de Villiers", "KL": "KL Rahul", "MSD": "MS Dhoni"}

SEASONS = list(range(2008, 2027))

# Player full names and nicknames, used for alias-aware entity checks in validation and answerability.
def entity_aliases() -> dict[str, str]:
    """lower-case alias → canonical name, for teams, venues, players."""
    out: dict[str, str] = {}
    out.update(TEAM_ALIASES)
    out.update({t.lower(): t for t in TEAMS})
    out.update(VENUE_ALIASES)
    out.update({k.lower(): v for k, v in PLAYER_FULL_NAMES.items()})
    out.update(PLAYER_NICKNAMES)
    return out


CASE_SENSITIVE_ALIASES = {**CASE_SENSITIVE_TEAM_CODES, **CASE_SENSITIVE_NICKNAMES}
