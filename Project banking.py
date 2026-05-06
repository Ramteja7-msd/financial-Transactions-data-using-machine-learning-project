import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv(r"C:\Users\ramte\Downloads\finance_dataset_sensus.csv")

# Clean data
df.columns = df.columns.str.lower().str.strip()
df["date"] = pd.to_datetime(df["date"])
df = df.drop_duplicates()

# Basic results
print("Shape:", df.shape)
print("\nMissing Values:\n", df.isnull().sum())
print("\nSummary:\n", df.describe())
print("\nTotal Amount:", df["amount"].sum())
print("Most Used Payment Method:", df["payment_method"].mode()[0])

# 1. Daily transaction trend
daily = df.groupby("date")["amount"].sum()

plt.figure(figsize=(8,5))
plt.plot(daily.index, daily.values)
plt.title("Daily Transaction Trend")
plt.xlabel("Date")
plt.ylabel("Amount")
plt.xticks(rotation=45)
plt.show()

# 2. Amount by city
city_data = df.groupby("city")["amount"].sum().sort_values(ascending=False)

plt.figure(figsize=(8,5))
sns.barplot(x=city_data.values, y=city_data.index)
plt.title("Amount by City")
plt.xlabel("Amount")
plt.ylabel("City")
plt.show()

# 3. Account type distribution
plt.figure(figsize=(6,6))
plt.pie(
    df["account_type"].value_counts(),
    labels=df["account_type"].value_counts().index,
    autopct="%1.1f%%"
)
plt.title("Account Type Distribution")
plt.show()

# 4. Amount vs Balance
plt.figure(figsize=(8,5))
sns.scatterplot(
    x="amount",
    y="balance_after_transaction",
    hue="transaction_type",
    data=df
)
plt.title("Amount vs Balance")
plt.xlabel("Amount")
plt.ylabel("Balance After Transaction")
plt.show()

# 5. Transaction amount boxplot
plt.figure(figsize=(8,5))
sns.boxplot(x=df["amount"])
plt.title("Transaction Amount")
plt.xlabel("Amount")
plt.show()

# 6. Correlation heatmap
plt.figure(figsize=(5,4))
sns.heatmap(
    df[["amount", "balance_after_transaction"]].corr(),
    annot=True,
    cmap="coolwarm"
)
plt.title("Correlation")
plt.show()

# 7. Payment method vs amount
plt.figure(figsize=(8,5))
sns.stripplot(x="payment_method", y="amount", data=df)
plt.title("Payment Method vs Amount")
plt.xticks(rotation=15)
plt.show()

# 8. Pair plot
sns.pairplot(df[["amount", "balance_after_transaction"]])
plt.show()

# 9. Monthly trend
monthly_trend = df.groupby(df["date"].dt.month)["amount"].sum()

plt.figure(figsize=(8,5))
monthly_trend.plot(kind="area")
plt.title("Monthly Transaction Trend")
plt.xlabel("Month")
plt.ylabel("Amount")
plt.show()

# 10. City-wise payment method
city_payment = df.pivot_table(
    values="amount",
    index="city",
    columns="payment_method",
    aggfunc="sum"
).fillna(0)

city_payment.plot(kind="bar", stacked=True, figsize=(8,5))
plt.title("City-wise Payment Method Amount")
plt.ylabel("Amount")
plt.xticks(rotation=45)
plt.show()

# 11. Log scaled amount distribution
plt.figure(figsize=(8,5))
sns.histplot(np.log1p(df["amount"]), kde=True)
plt.title("Log Scaled Amount Distribution")
plt.xlabel("log(amount)")
plt.show()

# 12. Correlation test
corr, p = pearsonr(df["amount"], df["balance_after_transaction"])
print("\nCorrelation:", corr)
print("P-value:", p)

# 13. Linear Regression
df["transaction_type_num"] = df["transaction_type"].map({
    "Credit": 1,
    "Debit": 0
})

X = df[["amount", "transaction_type_num"]]
y = df["balance_after_transaction"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

pred = model.predict(X_test)

print("R2 Score:", r2_score(y_test, pred))
