import json
import numpy as np
from dataclasses import dataclass, asdict
from typing import Optional, Tuple


@dataclass
class CameraParams:
    """Camera parameters for panorama-perspective conversion."""
    yaw: float = 0.0        # degrees
    pitch: float = 0.0      # degrees
    roll: float = 0.0       # degrees
    fov: float = 90.0       # degrees
    width: int = 800        # perspective image width
    height: int = 600       # perspective image height
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, d: dict) -> 'CameraParams':
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
    
    def save_json(self, filepath: str, extra: Optional[dict] = None):
        data = self.to_dict()
        if extra:
            data.update(extra)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    @classmethod
    def load_json(cls, filepath: str) -> Tuple['CameraParams', dict]:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        params = cls.from_dict(data)
        # Return extra fields (like paths, rect)
        extra = {k: v for k, v in data.items() if k not in cls.__dataclass_fields__}
        return params, extra
