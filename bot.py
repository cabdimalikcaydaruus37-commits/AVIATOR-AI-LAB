import os
import json
import logging
import telebot
import numpy as np

from telebot import types
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

TOKEN = os.getenv("BOT_TOKEN")

if not TOKEN:
    raise RuntimeError("BOT_TOKEN is missing")

bot = telebot.TeleBot(TOKEN)

DATA_FILE = "aviator_data.json"
user_data = {}

def load_data():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r") as f:
            return json.load(f)
    return []

def save_data(data):
    with open(DATA_FILE, "w") as f:
        json.dump(data, f)

def features(data, window=5):
    X, y = [], []

    for i in range(window, len(data)):
        previous = data[i-window:i]

        X.append([
            np.mean(previous),
            np.std(previous),
            np.min(previous),
            np.max(previous),
            previous[-1],
            sum(x >= 2 for x in previous),
            sum(x < 2 for x in previous)
        ])

        y.append(data[i])

    return np.array(X), np.array(y)

def analyze(data):
    if len(data) < 30:
        return None

    X, y = features(data)

    if len(X) < 20:
        return None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=5,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    latest = np.array([[
        np.mean(data[-5:]),
        np.std(data[-5:]),
        np.min(data[-5:]),
        np.max(data[-5:]),
        data[-1],
        sum(x >= 2 for x in data[-5:]),
        sum(x < 2 for x in data[-5:])
    ]])

    estimate = model.predict(latest)[0]

    return estimate, mae

@bot.message_handler(commands=["start"])
def start(message):
    keyboard = types.ReplyKeyboardMarkup(resize_keyboard=True)

    keyboard.row("📊 Statistics", "🧠 Analysis")
    keyboard.row("➕ Add Result", "📜 History")
    keyboard.row("📈 Model Accuracy")

    bot.send_message(
        message.chat.id,
        "✈️ AVIATOR AI LAB PRO\n\n"
        "Statistical and Machine Learning Analysis\n"
        "Educational research only.",
        reply_markup=keyboard
    )

@bot.message_handler(func=lambda m: m.text == "➕ Add Result")
def add_result(message):
    msg = bot.send_message(
        message.chat.id,
        "Enter a completed round result, e.g. 2.45"
    )
    bot.register_next_step_handler(msg, process_result)

def process_result(message):
    try:
        value = float(message.text)

        if not 1 <= value <= 10000:
            raise ValueError

        data = load_data()
        data.append(value)
        save_data(data)

        bot.send_message(
            message.chat.id,
            f"Saved completed result: {value}x"
        )

    except ValueError:
        bot.send_message(
            message.chat.id,
            "Invalid result. Enter a positive multiplier."
        )

@bot.message_handler(func=lambda m: m.text == "🧠 Analysis")
def analysis(message):
    data = load_data()

    if len(data) < 30:
        bot.send_message(
            message.chat.id,
            f"Need at least 30 results. Current: {len(data)}"
        )
        return

    result = analyze(data)

    estimate, mae = result

    bot.send_message(
        message.chat.id,
        "🧠 MACHINE LEARNING REPORT\n\n"
        f"Dataset: {len(data)} rounds\n"
        f"Model estimate: {estimate:.2f}x\n"
        f"Historical MAE: {mae:.2f}x\n\n"
        "This is an experimental statistical estimate, "
        "not knowledge of the next round."
    )

@bot.message_handler(func=lambda m: m.text == "📊 Statistics")
def statistics(message):
    data = load_data()

    if not data:
        bot.send_message(message.chat.id, "No data yet.")
        return

    bot.send_message(
        message.chat.id,
        f"Total rounds: {len(data)}\n"
        f"Average: {np.mean(data):.2f}x\n"
        f"Median: {np.median(data):.2f}x\n"
        f"Maximum: {max(data):.2f}x\n"
        f"Minimum: {min(data):.2f}x"
    )

@bot.message_handler(func=lambda m: m.text == "📜 History")
def history(message):
    data = load_data()

    if not data:
        bot.send_message(message.chat.id, "No history.")
        return

    text = "\n".join(
        f"{i+1}. {x}x"
        for i, x in enumerate(data[-15:])
    )

    bot.send_message(message.chat.id, text)

@bot.message_handler(func=lambda m: m.text == "📈 Model Accuracy")
def accuracy(message):
    data = load_data()

    if len(data) < 30:
        bot.send_message(
            message.chat.id,
            "Not enough data for model evaluation."
        )
        return

    _, mae = analyze(data)

    bot.send_message(
        message.chat.id,
        f"Historical Mean Absolute Error: {mae:.3f}x\n\n"
        "Lower error means better historical fit. "
        "It does not guarantee future accuracy."
    )

print("AVIATOR AI LAB PRO started")
bot.infinity_polling()
