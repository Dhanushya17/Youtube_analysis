# Updated YouTube Channel Performance Analysis - Complete Python Code
# This version adapts to your real YouTube Analytics dataset (with 70+ columns).
# It inspects the data first, maps to common columns, and performs analysis where possible.
# Make sure your CSV file is in the same directory as this script.

# Step 0: Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Set up plotting style for better visuals
sns.set(style="whitegrid")

# Step 1: Load the dataset
# Assuming the CSV file is named 'youtube_channel_performance.csv'
df = pd.read_csv('youtube_channel_performance.csv')

# Display the first few rows and column names to inspect
print("Dataset loaded successfully!")
print("First 5 rows:")
print(df.head())
print("\nAll column names (to help map them):")
print(df.columns.tolist())

# Step 2: Data Cleaning and Column Mapping
# Map your dataset's columns to the expected ones (adjust these if your column names differ)
# Common YouTube Analytics column names (based on typical exports):
column_mapping = {
    'video_id': 'ID',  # Or 'Video' if it's the video ID
    'title': 'Video title',  # Or 'Video Title'
    'upload_date': 'Video publish time',  # Or 'Published At'
    'views': 'Views',
    'likes': 'Likes',
    'comments': 'Comments',
    'subscribers_gained': 'Subscribers',  # Or 'New subscribers'
    'watch_time_minutes': 'Watch time (minutes)',  # YouTube often gives 'Watch time (hours)' – convert if needed
    'duration_minutes': 'Video Duration',  # Might be in seconds – convert to minutes
    'category': 'Category'  # If available; otherwise, skip category analysis
}

# Rename columns based on mapping (only if they exist)
df.rename(columns={v: k for k, v in column_mapping.items() if v in df.columns}, inplace=True)

# Convert upload_date to datetime if available
if 'upload_date' in df.columns:
    df['upload_date'] = pd.to_datetime(df['upload_date'], errors='coerce')

# Convert numeric columns to numbers (handle commas, etc.)
numeric_cols = ['views', 'likes', 'comments', 'subscribers_gained', 'watch_time_minutes', 'duration_minutes']
for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', ''), errors='coerce')

# Check for missing values and drop rows with NaN in key columns
print("\nMissing values before cleaning:")
print(df.isnull().sum())

df = df.dropna(subset=[col for col in numeric_cols if col in df.columns])

print("\nData cleaned! Shape:", df.shape)

# Step 3: Views vs Subscribers Analysis (if columns exist)
if 'views' in df.columns and 'subscribers_gained' in df.columns:
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x='views', y='subscribers_gained')
    plt.title('Views vs Subscribers Gained')
    plt.xlabel('Views')
    plt.ylabel('Subscribers Gained')
    plt.show()

    correlation = df['views'].corr(df['subscribers_gained'])
    print(f"\nCorrelation between Views and Subscribers Gained: {correlation:.2f}")
else:
    print("\nSkipping Views vs Subscribers: Required columns not found.")

# Step 4: Best Performing Videos (if columns exist)
if 'views' in df.columns:
    top_views = df.nlargest(10, 'views')[['title', 'views']] if 'title' in df.columns else df.nlargest(10, 'views')[['video_id', 'views']]
    print("\nTop 10 Videos by Views:")
    print(top_views)

    plt.figure(figsize=(12, 6))
    sns.barplot(data=top_views, x='views', y=top_views.columns[0], palette='Blues_d')
    plt.title('Top 10 Videos by Views')
    plt.xlabel('Views')
    plt.ylabel('Video Title/ID')
    plt.show()

if 'likes' in df.columns and 'comments' in df.columns and 'views' in df.columns:
    df['engagement_rate'] = (df['likes'] + df['comments']) / df['views']
    top_engagement = df.nlargest(10, 'engagement_rate')[['title', 'engagement_rate']] if 'title' in df.columns else df.nlargest(10, 'engagement_rate')[['video_id', 'engagement_rate']]
    print("\nTop 10 Videos by Engagement Rate:")
    print(top_engagement)

    plt.figure(figsize=(8, 6))
    sns.boxplot(data=df, y='engagement_rate')
    plt.title('Engagement Rate Distribution')
    plt.ylabel('Engagement Rate')
    plt.show()
else:
    print("\nSkipping Engagement Analysis: Required columns not found.")

# Step 5: Content Category Analysis (if category exists)
if 'category' in df.columns and 'views' in df.columns:
    avg_views_by_category = df.groupby('category')['views'].mean().sort_values(ascending=False)
    print("\nAverage Views by Category:")
    print(avg_views_by_category)

    plt.figure(figsize=(10, 6))
    avg_views_by_category.plot(kind='bar', color='skyblue')
    plt.title('Average Views by Category')
    plt.xlabel('Category')
    plt.ylabel('Average Views')
    plt.xticks(rotation=45)
    plt.show()
else:
    print("\nSkipping Category Analysis: Category column not found.")

# Step 6: Upload Timing Analysis (if upload_date exists)
if 'upload_date' in df.columns and 'views' in df.columns:
    df['day_of_week'] = df['upload_date'].dt.day_name()
    df['month'] = df['upload_date'].dt.month_name()

    avg_views_by_day = df.groupby('day_of_week')['views'].mean().reindex(['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'])
    print("\nAverage Views by Day of Week:")
    print(avg_views_by_day)

    plt.figure(figsize=(10, 6))
    avg_views_by_day.plot(kind='line', marker='o', color='green')
    plt.title('Average Views by Day of Week')
    plt.xlabel('Day of Week')
    plt.ylabel('Average Views')
    plt.grid(True)
    plt.show()

    avg_views_by_month = df.groupby('month')['views'].mean()
    print("\nAverage Views by Month:")
    print(avg_views_by_month)

    plt.figure(figsize=(10, 6))
    avg_views_by_month.plot(kind='bar', color='orange')
    plt.title('Average Views by Month')
    plt.xlabel('Month')
    plt.ylabel('Average Views')
    plt.xticks(rotation=45)
    plt.show()
else:
    print("\nSkipping Timing Analysis: Upload date or views column not found.")

# Step 7: Watch Time & Duration Analysis (if columns exist)
if 'duration_minutes' in df.columns and 'watch_time_minutes' in df.columns:
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x='duration_minutes', y='watch_time_minutes')
    plt.title('Video Duration vs Watch Time')
    plt.xlabel('Duration (Minutes)')
    plt.ylabel('Watch Time (Minutes)')
    plt.show()

    duration_watch_corr = df['duration_minutes'].corr(df['watch_time_minutes'])
    print(f"\nCorrelation between Duration and Watch Time: {duration_watch_corr:.2f}")
else:
    print("\nSkipping Duration Analysis: Required columns not found.")

# Step 8: Final Insights and Recommendations
print("\n--- FINAL INSIGHTS ---")
if 'views' in df.columns and 'subscribers_gained' in df.columns:
    print(f"1. Views vs Subscribers: Correlation is {correlation:.2f}. Focus on high-view videos to boost subscribers.")
if 'views' in df.columns:
    print(f"2. Best Videos: Top by views: {top_views.iloc[0][top_views.columns[0]]} with {top_views.iloc[0]['views']} views.")
if 'category' in df.columns and 'views' in df.columns:
    print(f"3. Categories: Best category by avg views: {avg_views_by_category.idxmax()} with {avg_views_by_category.max():.0f} avg views.")
if 'upload_date' in df.columns and 'views' in df.columns:
    print(f"4. Timing: Best day: {avg_views_by_day.idxmax()} with {avg_views_by_day.max():.0f} avg views.")
if 'duration_minutes' in df.columns and 'watch_time_minutes' in df.columns:
    print(f"5. Duration: Correlation with watch time is {duration_watch_corr:.2f}. Aim for optimal lengths based on data.")
print("6. Recommendations: Analyze available data for patterns; export more fields from YouTube Studio if needed.")

# Optional: Save cleaned dataset
df.to_csv('cleaned_youtube_data.csv', index=False)
print("\nCleaned dataset saved as 'cleaned_youtube_data.csv'.")

# End of script
print("\nAnalysis complete! Check the plots and insights above.")