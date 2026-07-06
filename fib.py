def fibonacci_fourth_term():
    a, b = 0, 1
    for _ in range(3):
        a, b = b, a + b
    
    return a

print(fibonacci_fourth_term())
