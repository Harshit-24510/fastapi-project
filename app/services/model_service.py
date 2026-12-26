import joblib
import pandas as pd
from app.core.config import settings
from app.cache.redis_cache import get_cached_prediction, set_cached_prediction

model=joblib.load(settings.MODEL_PATH)
def predict_car_price(input_data:dict):
    cached_result=get_cached_prediction(str(input_data))
    if cached_result:
        return cached_result
    
    input_df=pd.DataFrame([input_data])
    prediction=model.predict(input_df)
    result={"predicted_price":float(prediction[0])}
    
    set_cached_prediction(str(input_data),result)
    
    return result
