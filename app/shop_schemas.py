import json

from pydantic import BaseModel, Field, field_validator

GENDERS = {"men", "women", "unisex"}
FITS = {"slim", "regular", "relaxed", "oversized"}
OCCASIONS = {"casual", "work", "party", "wedding", "ethnic", "sport"}


class SizeChart(BaseModel):
    shoulder: float | None = Field(default=None, ge=20, le=80)
    chest: float | None = Field(default=None, ge=50, le=200)
    waist: float | None = Field(default=None, ge=40, le=200)
    hip: float | None = Field(default=None, ge=50, le=220)
    length: float | None = Field(default=None, ge=20, le=200)


class SizeEntry(BaseModel):
    size: str = Field(min_length=1, max_length=12)
    stock: int = Field(default=0, ge=0, le=100000)
    chart: SizeChart = SizeChart()


class ProductIn(BaseModel):
    name: str | None = Field(default=None, max_length=160)
    brand: str | None = Field(default=None, max_length=80)
    description: str | None = Field(default=None, max_length=4000)
    price: int | None = Field(default=None, ge=0, le=10_000_000)
    mrp: int | None = Field(default=None, ge=0, le=10_000_000)
    gender: str | None = None
    fabric: str | None = Field(default=None, max_length=80)
    fit_type: str | None = None
    elasticity: float | None = Field(default=None, ge=0, le=1)
    occasions: list[str] | None = None
    tags: list[str] | None = None
    sizes: list[SizeEntry] | None = Field(default=None, max_length=14)
    is_active: bool | None = None

    @field_validator("gender")
    @classmethod
    def _g(cls, v):
        if v is not None and v not in GENDERS:
            raise ValueError(f"gender must be one of {sorted(GENDERS)}")
        return v

    @field_validator("fit_type")
    @classmethod
    def _f(cls, v):
        if v is not None and v not in FITS:
            raise ValueError(f"fit_type must be one of {sorted(FITS)}")
        return v

    @field_validator("occasions")
    @classmethod
    def _o(cls, v):
        if v is not None and not set(v) <= OCCASIONS:
            raise ValueError(f"occasions must be from {sorted(OCCASIONS)}")
        return v


class Address(BaseModel):
    name: str = Field(min_length=2, max_length=80)
    phone: str = Field(pattern=r"^[0-9+\- ]{8,15}$")
    line1: str = Field(min_length=3, max_length=160)
    line2: str = Field(default="", max_length=160)
    city: str = Field(min_length=2, max_length=60)
    state: str = Field(min_length=2, max_length=60)
    pincode: str = Field(pattern=r"^[0-9]{6}$")


class OrderIn(BaseModel):
    address: Address
    payment_method: str = Field(default="cod", pattern="^(cod|upi|card)$")
    coupon: str = Field(default="", max_length=20)


class CartIn(BaseModel):
    garment_id: int
    size: str = Field(min_length=1, max_length=12)
    qty: int = Field(default=1, ge=1, le=10)


class CartPatch(BaseModel):
    qty: int = Field(ge=1, le=10)


class ReviewIn(BaseModel):
    rating: int = Field(ge=1, le=5)
    title: str = Field(default="", max_length=120)
    text: str = Field(default="", max_length=2000)


def csv(v: list[str] | None) -> str:
    return ",".join(sorted({x.strip().lower() for x in (v or []) if x.strip()}))


def split_csv(s: str | None) -> list[str]:
    return [x for x in (s or "").split(",") if x]


def sizes_of(g) -> list[dict]:
    try:
        v = json.loads(g.sizes or "[]")
        return v if isinstance(v, list) else []
    except ValueError:
        return []
