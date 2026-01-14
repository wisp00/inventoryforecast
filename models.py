from flask_sqlalchemy import SQLAlchemy
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy import ForeignKey, Integer, String, DateTime
from datetime import datetime
from sqlalchemy import Boolean
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()

class User(db.Model):
    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(50), unique=True, nullable=False)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    password: Mapped[str] = mapped_column(String(255), nullable=False)
    is_admin: Mapped[bool] = mapped_column(Boolean, default=True)

class Item(db.Model):
    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(255))
    name: Mapped[str] = mapped_column(String(255))

    models: Mapped[list["Model"]] = relationship("Model", back_populates='item')
    transactions: Mapped[list["Transaction"]] = relationship("Transaction", back_populates='item')
    converted_transactions: Mapped[list["ConvertedTransaction"]] = relationship("ConvertedTransaction", back_populates="item")

    def get_model(self, type) -> "Model":
        for model in self.models:
            if model.type == type:
                return model
        return None  

class Transaction(db.Model):
    id: Mapped[int] = mapped_column(primary_key=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("item.id"))
    item: Mapped["Item"] = relationship("Item", back_populates='transactions')
    qtype: Mapped[str] = mapped_column(String(10)) 
    date: Mapped[datetime] = mapped_column(DateTime)
    value: Mapped[int] = mapped_column(Integer)

class ConvertedTransaction(db.Model):
    id: Mapped[int] = mapped_column(primary_key=True)
    transaction_id: Mapped[int] = mapped_column(ForeignKey("transaction.id"))  
    item_id: Mapped[int] = mapped_column(ForeignKey("item.id"))
    item: Mapped["Item"] = relationship("Item")
    date: Mapped[datetime] = mapped_column(DateTime)
    converted_quantity: Mapped[float] = mapped_column(Integer)

class Model(db.Model):
    id: Mapped[int] = mapped_column(primary_key=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("item.id"))
    item: Mapped["Item"] = relationship("Item", back_populates='models')
    type: Mapped[str] = mapped_column(String(2))
    file_path: Mapped[str] = mapped_column(String(255))

