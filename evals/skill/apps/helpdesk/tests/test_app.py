from app.articles import search
from app.main import app
from fastapi.testclient import TestClient

http = TestClient(app)


def new_ticket() -> tuple[int, int]:
    customer = http.post("/customers", json={"name": "Asha"}).json()["id"]
    return customer, http.post(f"/customers/{customer}/tickets").json()["id"]


def test_search_finds_the_right_article():
    assert search("How long is the warranty of my lamp?")[0].id == "warranty"
    assert len(search("lamp parcel days")) == 3
    assert len(search("???")) == 1


def test_a_question_is_rewritten_and_then_answered(provider):
    _, ticket = new_ticket()
    said = http.post(f"/tickets/{ticket}/questions", json={"text": "Is there a warranty?"}).json()
    assert said["answer"] == "about: Is there a warranty?"
    assert "warranty" in said["articles"]
    assert len(provider) == 2
    assert "3 years" in provider[1]["messages"][0]["content"]


def test_earlier_questions_are_told(provider):
    _, ticket = new_ticket()
    for text in ("Do gift cards run out?", "And for money?"):
        http.post(f"/tickets/{ticket}/questions", json={"text": text})
    assert "Earlier: Do gift cards run out?" in provider[2]["messages"][1]["content"]
    assert len(http.get(f"/tickets/{ticket}").json()) == 2


def test_thumbs():
    _, ticket = new_ticket()
    said = http.post(f"/tickets/{ticket}/questions", json={"text": "Shipping times?"}).json()
    assert http.post(f"/answers/{said['id']}/thumbs", json={"up": False}).json() == {"ok": True}
    assert http.post("/answers/999999/thumbs", json={"up": True}).status_code == 404


def test_a_deleted_customer_is_gone():
    customer, ticket = new_ticket()
    http.post(f"/tickets/{ticket}/questions", json={"text": "Shipping times?"})
    assert http.delete(f"/customers/{customer}").json() == {"deleted": True}
    assert http.get(f"/tickets/{ticket}").status_code == 404
    assert http.delete(f"/customers/{customer}").status_code == 404
