import json
import numpy as np
from dataclasses import dataclass, asdict
from typing import Optional, Tuple


@dataclass
class CameraParams:
    """全景图-透视图转换的相机参数"""
    yaw: float = 0.0        # 度
    pitch: float = 0.0      # 度
    roll: float = 0.0       # 度
    fov: float = 90.0       # 度
    width: int = 800        # 透视图宽度
    height: int = 600       # 透视图高度
    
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
        # 返回额外字段（如路径、矩形区域）
        extra = {k: v for k, v in data.items() if k not in cls.__dataclass_fields__}
        return params, extra
