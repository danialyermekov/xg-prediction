from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ShotFeatures(BaseModel):
    x: float = Field(
        ge=0, le=100, description="Percentage of the field length from the goal line"
    )
    y: float = Field(
        ge=0, le=100, description="Percentage of the field width from the left sideline"
    )
    body_part: Literal["left_foot", "right_foot", "head_body", "other"] = Field(
        description="Body part used to take the shot"
    )
    is_penalty: Literal[0, 1] = Field(
        description="Whether the shot is a penalty kick (1) or not (0)"
    )
    is_free_kick: Literal[0, 1] = Field(
        description="Whether the shot is a free kick (1) or not (0)"
    )
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "x": 88.5,
                    "y": 50.0,
                    "body_part": "right_foot",
                    "is_penalty": 1,
                    "is_free_kick": 0,
                }
            ]
        },
    )

    @model_validator(mode="after")
    def check_shot_type(self) -> Self:
        if self.is_free_kick == 1 and self.is_penalty == 1:
            raise ValueError("Shot can not be penalty and freekick at the same time")
        return self


class PredictionResponse(BaseModel):
    xg: float = Field(ge=0, le=1)


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
