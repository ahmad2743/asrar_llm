from pydantic import BaseModel
from typing import Optional


class HouseEntry(BaseModel):
    maison: str
    title: str
    figure_name: str


class ThemeRequest(BaseModel):
    question: Optional[str] = ""
    mothers: list[str]
    daughters: list[str]
    nieces: list[str]
    right_witness: str
    left_witness: str
    judge: str
    reconciliator: str
    houses: list[HouseEntry]
