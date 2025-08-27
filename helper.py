import pandas as pd
import re

def preprocess(data):
    """
    Preprocess the WhatsApp chat text and return a cleaned DataFrame.
    Handles single-digit days/months and non-breaking spaces before AM/PM.
    """
    # Regex pattern to handle formats like: 5/30/25, 4:33 PM - Name: Message
    pattern = r'(\d{1,2}/\d{1,2}/\d{2,4}),\s(\d{1,2}:\d{2})[\u202f ]?(AM|PM|am|pm)?\s?-\s(.*?):\s(.*)'

    messages = []

    for line in data.split('\n'):
        match = re.match(pattern, line)
        if match:
            date = match.group(1)
            time = match.group(2) + (' ' + match.group(3) if match.group(3) else '')
            sender = match.group(4)
            message = match.group(5)
            messages.append([date, time.strip(), sender.strip(), message.strip()])

    df = pd.DataFrame(messages, columns=['date', 'time', 'sender', 'message'])

    # Combine date and time into datetime
    df['datetime'] = pd.to_datetime(df['date'] + ' ' + df['time'], errors='coerce')
    df.dropna(subset=['datetime'], inplace=True)

    # Extract additional time features
    df['day_name'] = df['datetime'].dt.day_name()
    df['month'] = df['datetime'].dt.month_name()
    df['year'] = df['datetime'].dt.year
    df['month_year'] = df['datetime'].dt.to_period('M').astype(str)
    df['day'] = df['datetime'].dt.day
    df['weekday'] = df['datetime'].dt.weekday

    return df
