from models.linear_model import run_linear_model
from models.lstm_model import run_lstm_model

print("Choose model:")
print("1. Linear Regression")
print("2. LSTM Neural Network")

choice = input("Enter choice (1 or 2): ")

if choice == "1":
    run_linear_model()
elif choice == "2":
    run_lstm_model()
else:
    print("Invalid choice.")
