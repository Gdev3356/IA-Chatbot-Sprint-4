import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict
from typing import Literal

# 1. Inicializar o APP FastAPI
app = FastAPI(
    title="API de Previsão de Rating Hospitalar",
    description="Uma API que prevê a avaliação geral (1-5) de um hospital baseado em seus indicadores.",
    version="1.0"
)

# 2. Carregar o modelo (pipeline) salvo
MODEL_FILENAME = 'hospital_rating_predictor_rf.pkl'
try:
    model = joblib.load(MODEL_FILENAME)
    print("Modelo carregado com sucesso.")
except FileNotFoundError:
    print(f"ERRO: Arquivo '{MODEL_FILENAME}' não encontrado.")
    model = None
except Exception as e:
    print(f"Erro ao carregar o modelo: {e}")
    model = None

# 3. Definir o "Formato de Entrada" (Schema) com Pydantic V2
class HospitalInput(BaseModel):
    # Configuração do modelo (substituiu class Config)
    model_config = ConfigDict(populate_by_name=True)

    # Fields com examples (plural no V2)
    State: str = Field(examples=["CA"])
    Hospital_Type: str = Field(alias="Hospital Type", examples=["Acute Care Hospitals"])
    Hospital_Ownership: str = Field(alias="Hospital Ownership", examples=["Proprietary"])
    Emergency_Services: bool = Field(alias="Emergency Services", examples=[True])
    Meets_criteria_for_meaningful_use_of_EHRs: bool = Field(
        alias="Meets criteria for meaningful use of EHRs", 
        examples=[True]
    )

    # Comparações nacionais (Literal restringe as opções)
    Mortality_national_comparison: Literal[
        "Above the national average", 
        "Same as the national average", 
        "Below the national average", 
        "Not Available"
    ] = Field(alias="Mortality national comparison")

    Safety_of_care_national_comparison: Literal[
        "Above the national average", 
        "Same as the national average", 
        "Below the national average", 
        "Not Available"
    ] = Field(alias="Safety of care national comparison")

    Readmission_national_comparison: Literal[
        "Above the national average", 
        "Same as the national average", 
        "Below the national average", 
        "Not Available"
    ] = Field(alias="Readmission national comparison")

    Patient_experience_national_comparison: Literal[
        "Above the national average", 
        "Same as the national average", 
        "Below the national average", 
        "Not Available"
    ] = Field(alias="Patient experience national comparison")

    Effectiveness_of_care_national_comparison: Literal[
        "Above the national average", 
        "Same as the national average", 
        "Below the national average", 
        "Not Available"
    ] = Field(alias="Effectiveness of care national comparison")

    Timeliness_of_care_national_comparison: Literal[
        "Above the national average", 
        "Same as the national average", 
        "Below the national average", 
        "Not Available"
    ] = Field(alias="Timeliness of care national comparison")

    Efficient_use_of_medical_imaging_national_comparison: Literal[
        "Above the national average", 
        "Same as the national average", 
        "Below the national average", 
        "Not Available"
    ] = Field(alias="Efficient use of medical imaging national comparison")


class PredictionOutput(BaseModel):
    predicted_rating: int = Field(examples=[4])


# 4. Criar o Endpoint de Previsão
@app.post("/predict", response_model=PredictionOutput)
def predict_rating(data: HospitalInput):
    """
    Recebe os dados de um hospital e retorna a previsão de avaliação (1-5).
    """
    if model is None:
        raise HTTPException(
            status_code=500, 
            detail="Modelo não foi carregado. Verifique os logs do servidor."
        )

    # Converter os dados de entrada Pydantic para um DataFrame do Pandas
    input_data = pd.DataFrame([data.model_dump(by_alias=True)])

    # IMPORTANTE: Aplicar a mesma conversão para string
    input_data = input_data.astype(str)

    # Fazer a predição
    try:
        prediction = model.predict(input_data)
        return {"predicted_rating": int(prediction[0])}

    except Exception as e:
        raise HTTPException(
            status_code=400, 
            detail=f"Erro durante a predição: {str(e)}"
        )


# Ponto de "hello world" para testar se a API está no ar
@app.get("/")
def read_root():
    return {
        "message": "API de Previsão de Hospitais está no ar! 🏥",
        "docs": "/docs",
        "status": "Modelo carregado" if model else "Erro: modelo não carregado"
    }


# Endpoint de health check
@app.get("/health")
def health_check():
    return {
        "status": "healthy" if model else "unhealthy",
        "model_loaded": model is not None
    }
