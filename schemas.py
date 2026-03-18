from pydantic import BaseModel
from typing import Optional


class HouseEntry(BaseModel):
    maison: str
    title: str
    figure_name: str


class ThemeRequest(BaseModel):
    question: Optional[str] = ""
    houses: list[HouseEntry]
