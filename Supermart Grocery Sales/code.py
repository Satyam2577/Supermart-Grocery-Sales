# ============================================================
# Supermart Grocery Sales - Retail Analytics Analysis Project
# ============================================================

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ------------------------------------------------------------
# 1. LOAD & CLEAN DATA
# ------------------------------------------------------------
file_path = "Supermart Grocery Sales - Retail Analytics Dataset.csv"
df = pd.read_csv(file_path)

print("✅ Dataset Loaded Successfully!")
print("Columns:", df.columns.tolist())
print("Shape:", df.shape)

# Detect Date column automatically
date_col = None
for col in df.columns:
    if "date" in col.lower():
        date_col = col
        break

if date_col:
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
else:
    print("⚠️ No Date column detected — please verify column names.")

# Drop nulls from Date
if date_col:
    df.dropna(subset=[date_col], inplace=True)

# Extract time features
if date_col:
    df['Year'] = df[date_col].dt.year
    df['Month'] = df[date_col].dt.month_name()
    df['Quarter'] = df[date_col].dt.to_period('Q').astype(str)
    df['Weekday'] = df[date_col].dt.day_name()

# Drop duplicates
df.drop_duplicates(inplace=True)

# ------------------------------------------------------------
# 2. FEATURE ENGINEERING
# ------------------------------------------------------------
if {'Sales', 'Profit'}.issubset(df.columns):
    df['Profit_Margin'] = np.where(df['Sales'] != 0, df['Profit'] / df['Sales'], 0)
else:
    print("⚠️ Missing 'Sales' or 'Profit' column — check your dataset.")

# ------------------------------------------------------------
# 3. BASIC KPIs
# ------------------------------------------------------------
print("\n--- BASIC STATISTICS ---")
# ✅ Compatible with all pandas versions
print(df.describe(include='all'))

total_sales = df['Sales'].sum()
total_profit = df['Profit'].sum()
avg_profit_margin = df['Profit_Margin'].mean() * 100

print(f"\n💰 Total Sales: ₹{total_sales:,.2f}")
print(f"📈 Total Profit: ₹{total_profit:,.2f}")
print(f"📊 Average Profit Margin: {avg_profit_margin:.2f}%")

# ------------------------------------------------------------
# 4. VISUALIZATIONS
# ------------------------------------------------------------

# 1️⃣ Sales by Category
if 'Category' in df.columns:
    cat_sales = df.groupby('Category', as_index=False)['Sales'].sum()
    fig1 = px.bar(cat_sales, x='Category', y='Sales',
                  title="Sales by Product Category",
                  color='Category', text_auto=True)
    fig1.show()

# 2️⃣ Monthly Sales Trend
if 'Month' in df.columns:
    month_order = ['January','February','March','April','May','June','July','August','September','October','November','December']
    df['Month'] = pd.Categorical(df['Month'], categories=month_order, ordered=True)
    monthly_sales = df.groupby('Month', as_index=False)['Sales'].sum().sort_values('Month')
    fig2 = px.line(monthly_sales, x='Month', y='Sales', title="Monthly Sales Trend", markers=True)
    fig2.show()

# 3️⃣ Sales by Region
if 'Region' in df.columns:
    fig3 = px.pie(df, names='Region', values='Sales', title="Sales Distribution by Region")
    fig3.show()

# 4️⃣ Top 10 Cities
if 'City' in df.columns:
    city_sales = (df.groupby('City', as_index=False)['Sales']
                    .sum().sort_values('Sales', ascending=False)
                    .head(10))
    fig4 = px.bar(city_sales, x='City', y='Sales',
                  title="Top 10 Cities by Sales", color='Sales', text_auto=True)
    fig4.show()

# 5️⃣ Yearly Sales Distribution
if 'Year' in df.columns:
    fig5 = px.pie(df, names='Year', values='Sales', hole=0.4,
                  title="Yearly Sales Distribution")
    fig5.show()

# 6️⃣ Sales vs Profit Correlation
if {'Sales','Profit'}.issubset(df.columns):
    fig6 = px.scatter(df, x='Sales', y='Profit',
                      color='Category' if 'Category' in df.columns else None,
                      title="Sales vs Profit Correlation",
                      hover_data=df.columns)
    fig6.show()

# 7️⃣ Sub-Category Treemap
if 'Sub-Category' in df.columns:
    fig7 = px.treemap(df, path=['Category','Sub-Category'], values='Sales',
                      title="Sales Distribution by Sub-Category")
    fig7.show()

# 8️⃣ Discount vs Profit Margin
if {'Discount','Profit_Margin'}.issubset(df.columns):
    fig8 = px.box(df, x='Category', y='Profit_Margin', color='Category',
                  title="Profit Margin Distribution by Category")
    fig8.show()

# 9️⃣ Quarterly Sales Comparison
if {'Year','Quarter'}.issubset(df.columns):
    quarter_sales = df.groupby(['Year','Quarter'], as_index=False)['Sales'].sum()
    fig9 = px.bar(quarter_sales, x='Quarter', y='Sales', color='Year',
                  title="Quarterly Sales Comparison")
    fig9.show()

# 🔟 Weekly Sales Pattern
if 'Weekday' in df.columns:
    weekday_sales = df.groupby('Weekday', as_index=False)['Sales'].sum()
    week_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
    weekday_sales['Weekday'] = pd.Categorical(weekday_sales['Weekday'], categories=week_order, ordered=True)
    weekday_sales.sort_values('Weekday', inplace=True)
    fig10 = px.bar(weekday_sales, x='Weekday', y='Sales',
                   title="Sales by Weekday", color='Weekday')
    fig10.show()

# ------------------------------------------------------------
# 5. INSIGHTS
# ------------------------------------------------------------
print("\n--- INSIGHTS ---")
if 'Category' in df.columns:
    top_category = df.groupby('Category')['Sales'].sum().idxmax()
    print(f"🛒 Highest Sales Category: {top_category}")

if 'City' in df.columns:
    top_city = df.groupby('City')['Sales'].sum().idxmax()
    print(f"🏙️ Top Performing City: {top_city}")

if 'Region' in df.columns:
    top_region = df.groupby('Region')['Sales'].sum().idxmax()
    print(f"🌍 Best Performing Region: {top_region}")

if 'Year' in df.columns:
    best_year = df.groupby('Year')['Sales'].sum().idxmax()
    print(f"📆 Best Performing Year: {best_year}")

print(f"💹 Overall Profit Margin: {avg_profit_margin:.2f}%")
print("\n✅ Analysis Completed Successfully!")
