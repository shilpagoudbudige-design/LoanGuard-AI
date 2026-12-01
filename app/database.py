"""SQLite database setup (SQLAlchemy 2.x)."""
from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from config import DB_PATH

DB_PATH.parent.mkdir(parents=True, exist_ok=True)
engine = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


class Application(Base):
    __tablename__ = "applications"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc))
    applicant_name: Mapped[str] = mapped_column(String(100), nullable=True)

    age: Mapped[int] = mapped_column(Integer)
    annual_income: Mapped[float] = mapped_column(Float)
    employment_length: Mapped[float] = mapped_column(Float)
    loan_amount: Mapped[float] = mapped_column(Float)
    loan_term: Mapped[int] = mapped_column(Integer)
    interest_rate: Mapped[float] = mapped_column(Float)
    debt_to_income: Mapped[float] = mapped_column(Float)
    credit_score: Mapped[int] = mapped_column(Integer)
    num_existing_loans: Mapped[int] = mapped_column(Integer)
    num_credit_inquiries: Mapped[int] = mapped_column(Integer)
    previous_delinquencies: Mapped[int] = mapped_column(Integer)
    revolving_utilization: Mapped[float] = mapped_column(Float)
    monthly_debt_payments: Mapped[float] = mapped_column(Float)
    loan_purpose: Mapped[str] = mapped_column(String(40), index=True)
    home_ownership: Mapped[str] = mapped_column(String(20))

    default_probability: Mapped[float] = mapped_column(Float)      # percent 0-100
    repayment_probability: Mapped[float] = mapped_column(Float)    # percent 0-100
    risk_score: Mapped[int] = mapped_column(Integer)
    risk_category: Mapped[str] = mapped_column(String(20), index=True)
    top_factors: Mapped[list] = mapped_column(JSON)
    report: Mapped[str] = mapped_column(Text)
    model_name: Mapped[str] = mapped_column(String(60))


def init_db():
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
