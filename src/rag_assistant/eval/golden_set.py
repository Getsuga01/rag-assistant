"""Golden Set for Evaluation - Load and manage golden set test cases."""

import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class GoldenSetItem(BaseModel):
    """A single item in the golden set."""

    id: str
    question: str
    expected_answer: str
    expected_sources: list[str] = Field(default_factory=list)
    category: str | None = None
    difficulty: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def matches_source(self, retrieved_source_id: str) -> bool:
        """Check if a retrieved source matches any expected source."""
        return retrieved_source_id in self.expected_sources


class GoldenSet(BaseModel):
    """Collection of golden set items for evaluation."""

    items: list[GoldenSetItem] = Field(default_factory=list)
    version: str = "1.0"
    description: str = ""

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self) -> Iterator[GoldenSetItem]:  # type: ignore[override]
        return iter(self.items)

    def __getitem__(self, index: int) -> GoldenSetItem:
        return self.items[index]

    @classmethod
    def load(cls, path: str | Path) -> "GoldenSet":
        """
        Load golden set from JSON or YAML file.

        Args:
            path: Path to the golden set file.

        Returns:
            GoldenSet instance.

        Raises:
            ValueError: If file format is not supported or file doesn't exist.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Golden set file not found: {path}")

        logger.info("Loading golden set from %s", path)

        if path.suffix.lower() == ".json":
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        elif path.suffix.lower() in (".yaml", ".yml"):
            with open(path, encoding="utf-8") as f:
                data = yaml.safe_load(f)
        else:
            raise ValueError(f"Unsupported file format: {path.suffix}. Use .json or .yaml")

        if not isinstance(data, list):
            raise ValueError("Golden set file must contain a list of items")

        items = [GoldenSetItem(**item) for item in data]
        logger.info("Loaded %d items from golden set", len(items))
        return cls(items=items)

    def save(self, path: str | Path) -> None:
        """
        Save golden set to JSON or YAML file.

        Args:
            path: Path to save the golden set file.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = [item.model_dump() for item in self.items]

        if path.suffix.lower() == ".json":
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        elif path.suffix.lower() in (".yaml", ".yml"):
            with open(path, "w", encoding="utf-8") as f:
                yaml.dump(data, f, allow_unicode=True, sort_keys=False)
        else:
            raise ValueError(f"Unsupported file format: {path.suffix}. Use .json or .yaml")

        logger.info("Saved %d items to golden set at %s", len(self.items), path)

    def filter(
        self,
        category: str | None = None,
        difficulty: str | None = None,
    ) -> "GoldenSet":
        """
        Filter golden set items by category and/or difficulty.

        Args:
            category: Filter by category.
            difficulty: Filter by difficulty.

        Returns:
            New GoldenSet with filtered items.
        """
        filtered_items = self.items
        if category:
            filtered_items = [item for item in filtered_items if item.category == category]
        if difficulty:
            filtered_items = [item for item in filtered_items if item.difficulty == difficulty]

        return GoldenSet(
            items=filtered_items,
            version=self.version,
            description=f"Filtered: category={category}, difficulty={difficulty}",
        )

    def get_categories(self) -> list[str]:
        """Get unique categories in the golden set."""
        return sorted({item.category for item in self.items if item.category})

    def get_difficulties(self) -> list[str]:
        """Get unique difficulties in the golden set."""
        return sorted({item.difficulty for item in self.items if item.difficulty})

    def stats(self) -> dict[str, Any]:
        """Get statistics about the golden set."""
        return {
            "total_items": len(self.items),
            "categories": self.get_categories(),
            "difficulties": self.get_difficulties(),
            "items_with_sources": sum(1 for item in self.items if item.expected_sources),
            "avg_expected_sources": sum(len(item.expected_sources) for item in self.items) / max(len(self.items), 1),
        }


def get_default_golden_set() -> GoldenSet:
    """Get the default golden set from the configured path."""
    from rag_assistant.core.config import settings

    path = settings.eval_golden_set_path
    try:
        return GoldenSet.load(path)
    except FileNotFoundError:
        logger.warning("Default golden set not found at %s, returning empty set", path)
        return GoldenSet(items=[])
