import pandas as pd
import numpy as np
import random

def generate_data(n=1000):
    products = ['Dairy', 'Meat', 'Produce', 'Seafood', 'Bakery']
    data = []
    
    for _ in range(n):
        product = random.choice(products)
        
        # Base realistic values
        if product == 'Meat':
            temp = random.uniform(-2, 4)
            hum = random.uniform(75, 95)
            max_age = 15
        elif product == 'Dairy':
            temp = random.uniform(2, 6)
            hum = random.uniform(80, 90)
            max_age = 30
        elif product == 'Produce':
            temp = random.uniform(0, 10)
            hum = random.uniform(85, 98)
            max_age = 20
        elif product == 'Seafood':
            temp = random.uniform(-4, 0)
            hum = random.uniform(70, 95)
            max_age = 10
        else: # Bakery
            temp = random.uniform(15, 22)
            hum = random.uniform(30, 60)
            max_age = 7
            
        age = random.randint(0, max_age + 15) # Some are expired
        power = random.uniform(5, 25)
        
        # Calculate spoilage probability
        # Risk increases with high temp, high humidity, and high age
        temp_factor = (temp - 0) / 10
        age_factor = age / max_age
        risk = (temp_factor * 0.4 + age_factor * 0.6)
        
        # Anomaly simulation (spikes)
        if random.random() < 0.05:
            temp += random.uniform(5, 15)
            power += random.uniform(10, 30)
            risk += 0.5
            
        spoiled = 1 if risk > 0.8 or age > max_age else 0
        shelf_life = max(0, max_age - age)
        
        data.append([temp, hum, power, product, age, spoiled, shelf_life])
        
    df = pd.DataFrame(data, columns=['temperature', 'humidity', 'power_usage', 'product_type', 'age_days', 'spoiled', 'shelf_life_days'])
    df.to_csv('dataset.csv', index=False)
    print("Dataset generated successfully: dataset.csv")

if __name__ == "__main__":
    generate_data(1000)
