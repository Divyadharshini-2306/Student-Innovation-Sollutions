"""SQLAlchemy ORM models for Verisweep."""
from datetime import datetime, timezone
from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    Boolean,
    Text,
    DateTime,
    ForeignKey,
)
from sqlalchemy.orm import relationship
from database import Base


def utcnow():
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(120), nullable=False)
    email = Column(String(160), unique=True, index=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(30), nullable=False, index=True)  # student | staff | mess_incharge | admin
    block = Column(String(80), nullable=True, default="Block A")
    created_at = Column(DateTime(timezone=True), default=utcnow)

    complaints_reported = relationship(
        "Complaint", foreign_keys="Complaint.reported_by", back_populates="reporter"
    )
    complaints_assigned = relationship(
        "Complaint", foreign_keys="Complaint.assigned_to", back_populates="assigned_staff"
    )
    tasks = relationship("Task", back_populates="staff")
    segregation_checks = relationship("SegregationCheck", back_populates="scanner")
    notifications = relationship("Notification", back_populates="user")


class Location(Base):
    __tablename__ = "locations"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(140), nullable=False)
    type = Column(String(40), nullable=False, index=True)  # toilet | bin | waste_point | hostel_block
    block = Column(String(80), nullable=False, index=True)
    qr_code = Column(String(120), unique=True, index=True, nullable=False)
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow)

    complaints = relationship("Complaint", back_populates="location")


class Complaint(Base):
    __tablename__ = "complaints"

    id = Column(Integer, primary_key=True, index=True)
    location_id = Column(Integer, ForeignKey("locations.id"), nullable=False, index=True)
    reported_by = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    assigned_to = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    category = Column(String(80), nullable=False)  # overflowing_bin | dirty_toilet | no_water | other
    description = Column(Text, nullable=True, default="")
    before_photo = Column(String(255), nullable=False)
    before_hash = Column(String(64), nullable=True, index=True)
    before_dhash = Column(String(32), nullable=True)
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)
    captured_at = Column(DateTime(timezone=True), nullable=True)
    status = Column(
        String(30), nullable=False, default="open", index=True
    )  # open | assigned | in_progress | verified | rejected | closed
    created_at = Column(DateTime(timezone=True), default=utcnow, index=True)
    assigned_at = Column(DateTime(timezone=True), nullable=True)
    resolved_at = Column(DateTime(timezone=True), nullable=True)

    location = relationship("Location", back_populates="complaints")
    reporter = relationship("User", foreign_keys=[reported_by], back_populates="complaints_reported")
    assigned_staff = relationship("User", foreign_keys=[assigned_to], back_populates="complaints_assigned")
    tasks = relationship("Task", back_populates="complaint", order_by="Task.id.desc()")


class Task(Base):
    __tablename__ = "tasks"

    id = Column(Integer, primary_key=True, index=True)
    complaint_id = Column(Integer, ForeignKey("complaints.id"), nullable=False, index=True)
    staff_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    after_photo = Column(String(255), nullable=True)
    after_hash = Column(String(64), nullable=True, index=True)
    after_dhash = Column(String(32), nullable=True)
    after_latitude = Column(Float, nullable=True)
    after_longitude = Column(Float, nullable=True)
    after_captured_at = Column(DateTime(timezone=True), nullable=True)
    ai_score = Column(Float, nullable=True)
    ai_result = Column(String(20), nullable=True)  # pass | fail
    ai_reason = Column(Text, nullable=True)
    ai_details = Column(Text, nullable=True)  # JSON breakdown
    is_fake_attempt = Column(Boolean, default=False)
    attempt_number = Column(Integer, default=1)
    created_at = Column(DateTime(timezone=True), default=utcnow)
    completed_at = Column(DateTime(timezone=True), nullable=True)

    complaint = relationship("Complaint", back_populates="tasks")
    staff = relationship("User", back_populates="tasks")


class SegregationCheck(Base):
    __tablename__ = "segregation_checks"

    id = Column(Integer, primary_key=True, index=True)
    location_id = Column(Integer, ForeignKey("locations.id"), nullable=True)
    block = Column(String(80), nullable=False, index=True)
    scanned_by = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    photo = Column(String(255), nullable=False)
    detected_type = Column(String(30), nullable=False)  # wet | dry | hazardous | mixed
    is_mixed = Column(Boolean, nullable=False, default=False)
    score = Column(Float, nullable=False)
    confidence = Column(Float, nullable=True, default=0.0)
    explanation = Column(Text, nullable=True)
    model_type = Column(String(60), default="heuristic_cv_stub")
    created_at = Column(DateTime(timezone=True), default=utcnow, index=True)

    scanner = relationship("User", back_populates="segregation_checks")
    location = relationship("Location")


class BlockScore(Base):
    __tablename__ = "block_scores"

    id = Column(Integer, primary_key=True, index=True)
    block = Column(String(80), nullable=False, index=True)
    week = Column(String(20), nullable=False, index=True)  # e.g. 2026-W52
    score = Column(Float, nullable=False, default=0.0)
    rank = Column(Integer, nullable=False, default=0)
    total_checks = Column(Integer, default=0)
    clean_checks = Column(Integer, default=0)
    mixed_checks = Column(Integer, default=0)
    badge = Column(String(40), nullable=True)
    updated_at = Column(DateTime(timezone=True), default=utcnow)


class MessRecord(Base):
    __tablename__ = "mess_records"

    id = Column(Integer, primary_key=True, index=True)
    date = Column(String(20), nullable=False, index=True)  # YYYY-MM-DD
    meal = Column(String(30), nullable=False, index=True)  # breakfast | lunch | snacks | dinner
    menu = Column(String(200), nullable=False)
    students_present = Column(Integer, nullable=False)
    food_cooked_kg = Column(Float, nullable=False)
    food_wasted_kg = Column(Float, nullable=False)
    is_holiday_or_exam = Column(Boolean, default=False)
    created_at = Column(DateTime(timezone=True), default=utcnow)


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    date = Column(String(20), nullable=False, index=True)
    meal = Column(String(30), nullable=False, index=True)
    menu = Column(String(200), nullable=True)
    students_expected = Column(Integer, nullable=True)
    is_holiday_or_exam = Column(Boolean, default=False)
    predicted_kg = Column(Float, nullable=False)
    actual_kg = Column(Float, nullable=True)
    baseline_kg = Column(Float, nullable=True)
    estimated_saved_kg = Column(Float, nullable=True)
    model_name = Column(String(80), default="RandomForestRegressor")
    created_at = Column(DateTime(timezone=True), default=utcnow)


class Notification(Base):
    __tablename__ = "notifications"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    message = Column(Text, nullable=False)
    type = Column(String(20), default="info")  # info | success | warning | danger
    is_read = Column(Boolean, default=False, index=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, index=True)

    user = relationship("User", back_populates="notifications")
