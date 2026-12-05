"""Hybrid Intent Classifier: Rule-Based Recognition + scikit-learn ML Model."""

from __future__ import annotations

import re
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from nlp_processor import ProcessedText

SUPPORTED_INTENTS = ("SELECT", "COUNT", "AGGREGATE", "INSERT", "UPDATE", "DELETE")

# Curated training dataset for the scikit-learn TF-IDF + LogisticRegression classifier.
_TRAINING_EXAMPLES: list[tuple[str, str]] = [
    # SELECT
    ("show all students", "SELECT"),
    ("list all courses", "SELECT"),
    ("get student names and grades", "SELECT"),
    ("find students from Chennai", "SELECT"),
    ("find students older than 20", "SELECT"),
    ("display students whose grade is A", "SELECT"),
    ("show the top 3 students", "SELECT"),
    ("sort students by age", "SELECT"),
    ("retrieve all records from enrollments", "SELECT"),
    ("who are the students in Mumbai", "SELECT"),
    ("show students enrolled in each course", "SELECT"),
    ("which courses have 4 credits", "SELECT"),
    ("get all instructors", "SELECT"),
    ("show students younger than 21 ordered by name", "SELECT"),
    ("fetch the first 5 courses", "SELECT"),
    # COUNT
    ("count all students", "COUNT"),
    ("how many students are there", "COUNT"),
    ("count students in each city", "COUNT"),
    ("how many courses are offered", "COUNT"),
    ("total number of students with grade A", "COUNT"),
    ("count enrollments per course", "COUNT"),
    ("number of students from Chennai", "COUNT"),
    ("how many students are older than 20", "COUNT"),
    ("count total courses", "COUNT"),
    ("give me the count of students by grade", "COUNT"),
    # AGGREGATE
    ("find the average student age", "AGGREGATE"),
    ("what is the average age of students", "AGGREGATE"),
    ("calculate the total credits of all courses", "AGGREGATE"),
    ("find the minimum student age", "AGGREGATE"),
    ("what is the maximum age among students", "AGGREGATE"),
    ("sum of credits for all courses", "AGGREGATE"),
    ("average age by city", "AGGREGATE"),
    ("highest age in students", "AGGREGATE"),
    ("youngest student age", "AGGREGATE"),
    ("oldest student age", "AGGREGATE"),
    ("total credits per instructor", "AGGREGATE"),
    ("mean age of students in Chennai", "AGGREGATE"),
    # INSERT
    ("add a new student named Kiran age 20 grade A city Chennai", "INSERT"),
    ("insert a student with name Maya, age 21, grade B, city Pune", "INSERT"),
    ("create a new course called AI with 4 credits", "INSERT"),
    ("add record to students", "INSERT"),
    ("insert new row into courses", "INSERT"),
    ("register a new student", "INSERT"),
    ("put a new student in the database", "INSERT"),
    # UPDATE
    ("update student Aarav grade to A", "UPDATE"),
    ("change city to Bengaluru where name is Diya", "UPDATE"),
    ("modify credits to 4 for course Database Systems", "UPDATE"),
    ("set grade to B where id is 3", "UPDATE"),
    ("update age to 22 for students from Chennai", "UPDATE"),
    ("edit student record", "UPDATE"),
    # DELETE
    ("delete student where id is 5", "DELETE"),
    ("remove students from Pune", "DELETE"),
    ("delete all enrollments for student 2", "DELETE"),
    ("remove course named Web Development", "DELETE"),
    ("delete records where grade is C", "DELETE"),
    ("erase student with name Karthik", "DELETE"),
]


@dataclass
class IntentResult:
    intent: str
    rule_intent: str | None
    ml_intent: str
    ml_confidence: float
    source: str

    def to_dict(self) -> dict[str, object]:
        return {
            "intent": self.intent,
            "rule_intent": self.rule_intent,
            "ml_intent": self.ml_intent,
            "ml_confidence": round(self.ml_confidence, 4),
            "source": self.source,
        }


class IntentClassifier:
    """Combines deterministic rule-based matching with a scikit-learn ML classifier."""

    def __init__(self) -> None:
        texts = [text for text, _ in _TRAINING_EXAMPLES]
        labels = [label for _, label in _TRAINING_EXAMPLES]
        self._pipeline: Pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        )
        self._pipeline.fit(texts, labels)

    def _rule_based_intent(self, text: str) -> str | None:
        lower = text.lower()

        # Write intents checked first when explicit action verbs appear at the start or clearly.
        if re.search(r"\b(delete|remove|erase)\b", lower):
            return "DELETE"
        if re.search(r"\b(update|change|modify|set)\b", lower) and not re.search(
            r"\b(show|list|find|get|select|count|average|sum)\b", lower
        ):
            return "UPDATE"
        if re.search(r"\b(insert|add)\b", lower) and not re.search(
            r"\b(show|list|find|get|select)\b", lower
        ):
            return "INSERT"

        # COUNT intent
        if re.search(r"\b(count|how many|number of|total number of)\b", lower):
            return "COUNT"

        # AGGREGATE intent
        if re.search(
            r"\b(average|avg|mean|sum|total|minimum|min|maximum|max|lowest|highest|youngest|oldest)\b",
            lower,
        ):
            # If user says "top 3" or "show students ordered by age", that's SELECT;
            # here we matched explicit aggregate terms.
            # Note: "show the oldest student" -> could be AGGREGATE or SELECT ORDER BY LIMIT 1.
            # If "average/avg/mean/sum/total/min/max/minimum/maximum" -> definitely AGGREGATE.
            if re.search(r"\b(average|avg|mean|sum|total|minimum|min|maximum|max)\b", lower):
                return "AGGREGATE"
            if re.search(r"\b(lowest|highest|youngest|oldest)\b", lower) and not re.search(
                r"\b(show|list|find|who)\b", lower
            ):
                return "AGGREGATE"

        # SELECT intent
        if re.search(
            r"\b(show|list|find|get|display|retrieve|fetch|select|who|which|what|sort|order|top|first)\b",
            lower,
        ):
            return "SELECT"

        return None

    def classify(self, processed: ProcessedText) -> IntentResult:
        """Classify intent using both rule-based logic and the scikit-learn ML model."""
        text = processed.normalized_text
        if not text:
            return IntentResult(
                intent="SELECT",
                rule_intent=None,
                ml_intent="SELECT",
                ml_confidence=0.0,
                source="default",
            )

        probs = self._pipeline.predict_proba([text])[0]
        classes = list(self._pipeline.classes_)
        best_idx = int(probs.argmax())
        ml_intent = str(classes[best_idx])
        ml_confidence = float(probs[best_idx])

        rule_intent = self._rule_based_intent(text)

        if rule_intent is not None:
            source = "rule+ml" if rule_intent == ml_intent else "rule-based"
            final_intent = rule_intent
        else:
            source = "ml-classifier"
            final_intent = ml_intent

        return IntentResult(
            intent=final_intent,
            rule_intent=rule_intent,
            ml_intent=ml_intent,
            ml_confidence=ml_confidence,
            source=source,
        )
