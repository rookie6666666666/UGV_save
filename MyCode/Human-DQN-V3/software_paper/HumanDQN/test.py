import os

model_dir = os.path.join(os.path.dirname(__file__), '..', 'Main', 'model')
os.makedirs(model_dir, exist_ok=True)
model_path = os.path.join(model_dir, f'model_name1.txt')
with open(model_path, 'w') as file:
    file.write(f"1\n")
