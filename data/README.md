# Data

The dataset used in this project is **not included in this repository**. It contains ~89,000 Lending Club loan records and was provided as part of a university course dataset.

---

## Dataset Overview

| Property | Value |
|---|---|
| Source | Lending Club loan data (course-provided) |
| Records | ~89,451 rows |
| Table name | `lending` |
| Database | `proj3` (MySQL) |

### Features

| Column | Type | Description |
|---|---|---|
| `loanID` | INT | Unique loan identifier |
| `loan_default` | INT | Target variable — 1 = defaulted, 0 = did not default |
| `loan_amnt` | FLOAT | Requested loan amount ($) |
| `adjusted_annual_inc` | FLOAT | Borrower annual income, adjusted ($) |
| `pct_loan_income` | FLOAT | Loan amount as a percentage of annual income |
| `dti` | FLOAT | Debt-to-income ratio |
| `residence_property` | VARCHAR | Housing situation — Own or Rent |
| `months_since_first_credit` | INT | Length of credit history in months |
| `inq_last_6mths` | INT | Number of credit inquiries in the last 6 months |
| `open_acc` | INT | Number of open credit accounts |
| `bc_util` | FLOAT | Bankcard utilization rate (%) |
| `num_accts_ever_120_pd` | INT | Number of accounts ever 120+ days past due |
| `pub_rec_bankruptcies` | INT | Number of public record bankruptcies |

### Class Distribution

| Class | Count | Percentage |
|---|---|---|
| 0 — No Default | ~77,365 | 87.47% |
| 1 — Default | ~11,086 | 12.53% |

The dataset is imbalanced (~88/12 split), which directly affects model performance. See the main README for details on how this was handled.

---

## Local Setup Instructions

To run this project locally you need XAMPP (MySQL) and R with RStudio.

### Step 1 — Install XAMPP
Download from [apachefriends.org](https://www.apachefriends.org) and install. Open the XAMPP Control Panel and start the **MySQL** service.

### Step 2 — Create the database
Open your browser and go to `http://localhost/phpmyadmin`. In the left sidebar click **New** and create a database named `proj3`.

### Step 3 — Recreate the schema and import the data
A `schema.sql` file is included in this folder. Run it in phpMyAdmin to create the `lending` table with the correct structure:

1. Select the `proj3` database in phpMyAdmin
2. Click the **SQL** tab
3. Paste the contents of `schema.sql` and click **Go**

If you have access to the original dataset, import it into the `lending` table afterward. The column structure matches the schema file.

### Step 4 — Set environment variables
The R script reads database credentials from environment variables. Set these before running:

```r
Sys.setenv(DB_USER = "root", DB_PASS = "")
```

Or add them permanently to your `.Renviron` file:
```
DB_USER=root
DB_PASS=
```

The defaults (`root` with no password) match a standard local XAMPP installation.

### Step 5 — Install R packages
Uncomment and run the install line at the top of `r/proj3_improved.R`:

```r
install.packages(c('tidyverse', 'ggplot2', 'caret', 'e1071', 'klaR', 'RMySQL'))
```

### Step 6 — Run the project
Open `r/proj3_improved.R` in RStudio with XAMPP running, then press `Ctrl + Shift + S` to source the full script.

---

## A Note on the SQL Analytics

The queries in `sql/sql_analytics.sql` run directly against the `proj3.lending` table in MySQL. Open phpMyAdmin at `http://localhost/phpmyadmin`, select the `proj3` database, click the **SQL** tab, and paste any query from that file to run it.