"""Event Extraction and Classification service."""
from typing import List, Dict
from app.models.schemas import ExtractedEvent, SemanticRoles, ExtractedAttributes


class EventExtractor:
    """Extracts events, determines event types, and associates participants."""

    # Semantic taxonomy mapping predicate lemmas to high-level Event Types
    EVENT_TYPE_MAPPING = {
        "Discovery": {"discover", "find", "observe", "detect", "isolate", "unearth", "identify", "reveal"},
        "Award": {"win", "receive", "award", "confer", "bestow", "honor", "grant", "obtain"},
        "Creation": {"invent", "create", "author", "write", "compose", "build", "construct", "develop", "found", "establish", "design"},
        "LifeEvent": {"born", "bear", "die", "marry", "graduate", "pass", "retire"},
        "Transaction": {"buy", "sell", "acquire", "purchase", "pay", "fund", "invest", "finance"},
        "Movement": {"travel", "move", "migrate", "arrive", "depart", "fly", "visit", "relocate", "reach"},
        "Employment": {"work", "appoint", "hire", "serve", "join", "lead", "elect", "resign"},
        "Statement": {"state", "say", "declare", "announce", "claim", "report", "argue", "publish"},
        "Conflict": {"fight", "attack", "invade", "defeat", "battle", "kill", "surrender"},
    }

    def extract_event(
        self, 
        roles: SemanticRoles, 
        attributes: ExtractedAttributes
    ) -> ExtractedEvent:
        """Classify the event type and assemble participants from semantic roles and attributes."""
        lemma = roles.predicate_lemma.lower()
        
        # Determine event category
        event_type = "GenericEvent"
        for category, lemmas in self.EVENT_TYPE_MAPPING.items():
            if lemma in lemmas:
                event_type = category
                break

        # Collect unique participants
        participants: List[str] = []
        if roles.agent and roles.agent not in participants:
            participants.append(roles.agent)
        if roles.patient and roles.patient not in participants:
            participants.append(roles.patient)
        if roles.recipient and roles.recipient not in participants:
            participants.append(roles.recipient)

        # Include recognized named entities not yet captured
        for ent in attributes.entities:
            ent_name = ent.get("text", "")
            if ent_name and ent_name not in participants:
                # Add if not a temporal expression
                if ent.get("label") not in ["DATE", "TIME", "CARDINAL"]:
                    participants.append(ent_name)

        return ExtractedEvent(
            event_type=event_type,
            trigger=roles.predicate,
            participants=participants,
            main_action=roles.predicate_lemma or roles.predicate
        )
