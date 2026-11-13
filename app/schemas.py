from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field

from .models import JobStatus, Role


class RegisterIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    full_name: str = Field(default="", max_length=120)


class LoginIn(BaseModel):
    email: EmailStr
    password: str


class RefreshIn(BaseModel):
    refresh_token: str


class TokenOut(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    email: EmailStr
    full_name: str
    role: Role
    is_active: bool
    created_at: datetime


class UserUpdate(BaseModel):
    role: Role | None = None
    is_active: bool | None = None


class GarmentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    name: str
    category: str
    is_active: bool
    image_url: str = ""


class JobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    user_id: int
    garment_id: int
    status: JobStatus
    error: str | None = None
    created_at: datetime
    finished_at: datetime | None = None
    result_url: str | None = None


class ProfileIn(BaseModel):
    height_cm: float = Field(ge=100, le=230)
    chest_cm: float | None = Field(default=None, ge=50, le=200)
    waist_cm: float | None = Field(default=None, ge=40, le=200)
    hip_cm: float | None = Field(default=None, ge=50, le=200)
    shoulder_cm: float | None = Field(default=None, ge=20, le=80)
    torso_cm: float | None = Field(default=None, ge=20, le=100)
    arm_cm: float | None = Field(default=None, ge=30, le=110)
    inseam_cm: float | None = Field(default=None, ge=30, le=130)
    depth_ratio: float | None = Field(default=None, ge=0.3, le=1.2)
    size: str | None = Field(default=None, pattern="^(XS|S|M|L|XL|XXL)$")


class ProfileOut(ProfileIn):
    model_config = ConfigDict(from_attributes=True)
    updated_at: datetime
