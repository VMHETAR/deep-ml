def wrongness(forecast, actual):
    # forecast, actual: temperatures, one per day
    # return how wrong the forecast was (0 = perfect)
    total = 0 
    for i in range(len(forecast)):
        error = (forecast[i] - actual[i]) ** 2
        total += error
    return total / len(forecast)