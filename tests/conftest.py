"""
Shared pytest fixtures for the recommendation system test suite.
"""
import os
import tempfile
import shutil
from pathlib import Path
from typing import Dict, Any, Generator
from unittest.mock import Mock, MagicMock

import pytest
import numpy as np
import pandas as pd


# Temporary directory fixtures
@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Provide a temporary directory that gets cleaned up after the test."""
    temp_path = Path(tempfile.mkdtemp())
    try:
        yield temp_path
    finally:
        shutil.rmtree(temp_path, ignore_errors=True)


@pytest.fixture
def temp_file(temp_dir: Path) -> Path:
    """Provide a temporary file path within a temporary directory."""
    return temp_dir / "test_file.tmp"


# Configuration fixtures
@pytest.fixture
def mock_config() -> Dict[str, Any]:
    """Provide mock configuration for testing."""
    return {
        "database": {
            "host": "localhost",
            "port": 27017,
            "name": "test_db"
        },
        "model": {
            "batch_size": 32,
            "epochs": 10,
            "learning_rate": 0.001
        },
        "storage": {
            "bucket_name": "test-bucket",
            "project_id": "test-project"
        }
    }


@pytest.fixture
def mock_env_vars(monkeypatch):
    """Set up mock environment variables for testing."""
    env_vars = {
        "GOOGLE_CLOUD_PROJECT": "test-project",
        "MONGO_URL": "mongodb://localhost:27017/test",
        "BIGQUERY_DATASET": "test_dataset",
        "GCS_BUCKET": "test-bucket"
    }
    for key, value in env_vars.items():
        monkeypatch.setenv(key, value)
    return env_vars


# Database fixtures
@pytest.fixture
def mock_mongodb():
    """Mock MongoDB client and database."""
    mock_client = Mock()
    mock_db = Mock()
    mock_collection = Mock()
    
    # Configure the mock to behave like a MongoDB client
    mock_client.__getitem__ = Mock(return_value=mock_db)
    mock_db.__getitem__ = Mock(return_value=mock_collection)
    
    return {
        "client": mock_client,
        "db": mock_db,
        "collection": mock_collection
    }


@pytest.fixture
def mock_bigquery_client():
    """Mock Google BigQuery client."""
    mock_client = Mock()
    mock_job = Mock()
    mock_result = Mock()
    
    mock_job.result.return_value = mock_result
    mock_client.query.return_value = mock_job
    
    return mock_client


# Storage fixtures
@pytest.fixture
def mock_gcs_client():
    """Mock Google Cloud Storage client."""
    mock_client = Mock()
    mock_bucket = Mock()
    mock_blob = Mock()
    
    mock_client.bucket.return_value = mock_bucket
    mock_bucket.blob.return_value = mock_blob
    
    return {
        "client": mock_client,
        "bucket": mock_bucket,
        "blob": mock_blob
    }


# Data fixtures
@pytest.fixture
def sample_user_data() -> pd.DataFrame:
    """Provide sample user data for testing."""
    return pd.DataFrame({
        "user_id": [1, 2, 3, 4, 5],
        "level": [100, 150, 200, 120, 180],
        "job": ["warrior", "mage", "archer", "thief", "pirate"],
        "gender": ["M", "F", "M", "F", "M"],
        "server": ["scania", "bera", "aurora", "scania", "bera"]
    })


@pytest.fixture
def sample_item_data() -> pd.DataFrame:
    """Provide sample item data for testing."""
    return pd.DataFrame({
        "item_id": [1001, 1002, 1003, 1004, 1005],
        "item_name": ["Hat A", "Top B", "Bottom C", "Shoes D", "Weapon E"],
        "category": ["hat", "top", "bottom", "shoes", "weapon"],
        "level_req": [50, 60, 70, 80, 90],
        "job_req": ["all", "warrior", "mage", "all", "archer"]
    })


@pytest.fixture
def sample_feedback_data() -> pd.DataFrame:
    """Provide sample feedback data for testing."""
    return pd.DataFrame({
        "user_id": [1, 2, 3, 1, 2],
        "item_id": [1001, 1002, 1003, 1004, 1001],
        "rating": [5, 3, 4, 2, 5],
        "feedback_type": ["like", "neutral", "like", "dislike", "like"]
    })


@pytest.fixture
def sample_image_data() -> np.ndarray:
    """Provide sample image data for testing."""
    # Create a small RGB image (32x32x3)
    return np.random.randint(0, 255, size=(32, 32, 3), dtype=np.uint8)


# Model fixtures
@pytest.fixture
def mock_torch_model():
    """Mock PyTorch model for testing."""
    mock_model = Mock()
    mock_model.eval.return_value = mock_model
    mock_model.forward.return_value = Mock()
    mock_model.state_dict.return_value = {}
    return mock_model


@pytest.fixture
def mock_model_predictor():
    """Mock model predictor for testing."""
    mock_predictor = Mock()
    mock_predictor.predict.return_value = np.array([0.8, 0.6, 0.9, 0.7, 0.5])
    mock_predictor.load_model.return_value = True
    return mock_predictor


# API fixtures
@pytest.fixture
def mock_fastapi_client():
    """Mock FastAPI test client."""
    from fastapi.testclient import TestClient
    mock_client = Mock(spec=TestClient)
    
    # Mock successful responses
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"status": "success"}
    
    mock_client.get.return_value = mock_response
    mock_client.post.return_value = mock_response
    mock_client.put.return_value = mock_response
    mock_client.delete.return_value = mock_response
    
    return mock_client


# Utility fixtures
@pytest.fixture
def mock_logger():
    """Mock logger for testing."""
    return Mock()


@pytest.fixture
def sample_model_config() -> Dict[str, Any]:
    """Provide sample model configuration."""
    return {
        "model_name": "test_model",
        "input_dim": 128,
        "hidden_dim": 64,
        "output_dim": 32,
        "dropout": 0.2,
        "batch_size": 16,
        "learning_rate": 0.001,
        "epochs": 5
    }


@pytest.fixture
def sample_inference_config() -> Dict[str, Any]:
    """Provide sample inference configuration."""
    return {
        "model_path": "/tmp/test_model.pth",
        "batch_size": 8,
        "device": "cpu",
        "threshold": 0.5
    }


# Cleanup fixtures
@pytest.fixture(autouse=True)
def cleanup_temp_files():
    """Automatically cleanup temporary files after each test."""
    yield
    # Cleanup any remaining temp files that might have been created
    temp_patterns = ["/tmp/test_*", "/tmp/*_test.*"]
    import glob
    for pattern in temp_patterns:
        for filepath in glob.glob(pattern):
            try:
                if os.path.isfile(filepath):
                    os.unlink(filepath)
                elif os.path.isdir(filepath):
                    shutil.rmtree(filepath, ignore_errors=True)
            except (OSError, FileNotFoundError):
                pass  # Ignore errors during cleanup