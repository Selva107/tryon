from .models import AuditLog


def log_action(db, user_id, action: str, detail: str = ""):
    db.add(AuditLog(user_id=user_id, action=action, detail=detail[:1000]))
    db.commit()
