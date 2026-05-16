import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import pickle
import tempfile

import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import make_classification
from sklearn.svm import OneClassSVM


@pytest.fixture
def client():
    import importlib
    import sys

    for module in list(sys.modules.keys()):
        if 'api_mlops_project' in module:
            del sys.modules[module]

    from api_mlops_project.model_registry import ModelRegistry

    ModelRegistry._instance = None
    ModelRegistry._models = {}
    ModelRegistry._default_model_name = 'default'

    from api_mlops_project.main import app

    yield TestClient(app)

    for module in list(sys.modules.keys()):
        if 'api_mlops_project' in module:
            del sys.modules[module]


from api_mlops_project.model_registry import (
    InvalidConfigError,
    ModelNotFoundError,
    ModelRegistry,
)


@pytest.fixture
def temp_model_file():
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import (
        PolynomialFeatures,
        QuantileTransformer,
        StandardScaler,
    )

    X_raw, _ = make_classification(
        n_samples=200, n_features=3, n_informative=2, n_redundant=0, random_state=42
    )

    prep_pipeline = Pipeline([
        ('expand_features', PolynomialFeatures(degree=2)),
        ('qtransf', QuantileTransformer(output_distribution='normal')),
        ('poly_feature', PolynomialFeatures(degree=2)),
        ('stdscaler', StandardScaler(with_mean=True, with_std=True)),
    ])

    X_processed = prep_pipeline.fit_transform(X_raw)

    model = OneClassSVM(kernel='rbf', gamma=0.1, nu=0.1)
    model.fit(X_processed)

    with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
        pickle.dump(model, f)
        temp_path = f.name

    yield temp_path
    os.unlink(temp_path)


@pytest.fixture
def temp_config_file(temp_model_file):
    config = {
        "steps": {
            "expand_features": {"PolynomialFeatures": {"degree": 2}},
            "qtransf": {"QuantileTransformer": {"output_distribution": "normal"}},
            "poly_feature": {"PolynomialFeatures": {"degree": 2}},
            "stdscaler": {"StandardScaler": {"with_mean": True, "with_std": True}},
            "model": temp_model_file,
        }
    }

    with tempfile.NamedTemporaryFile(suffix='.jsonc', delete=False, mode='w') as f:
        json.dump(config, f)
        temp_path = f.name

    yield temp_path
    os.unlink(temp_path)


class TestBackwardCompatibility:
    def test_predict_old_flat_format(self, client):
        response = client.post(
            '/predict',
            json={
                'vibration_x': 45.2947443182,
                'vibration_y': 91.0739650974,
                'vibration_z': 10.2298092532,
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data['status'] == 'success'
        assert 'predicted_class' in data
        assert data['model_name'] == 'default'

    def test_predict_batch_old_list_format(self, client):
        response = client.post(
            '/predict_batch',
            json=[
                {
                    'vibration_x': 44.9700689935,
                    'vibration_y': 90.0999391234,
                    'vibration_z': 10.2298092532,
                },
                {
                    'vibration_x': 45.2947443182,
                    'vibration_y': 91.0739650974,
                    'vibration_z': 10.2298092532,
                },
            ],
        )
        assert response.status_code == 200
        data = response.json()
        assert data['status'] == 'success'
        assert 'predicted_class' in data
        assert data['model_name'] == 'default'

    def test_predict_path_no_body(self, client):
        response = client.post('/predict_path')
        assert response.status_code == 200
        data = response.json()
        assert data['status'] == 'success'
        assert 'predicted_class' in data
        assert data['model_name'] == 'default'

    def test_predict_new_format(self, client):
        response = client.post(
            '/predict',
            json={
                'data': {
                    'vibration_x': 45.2947443182,
                    'vibration_y': 91.0739650974,
                    'vibration_z': 10.2298092532,
                }
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data['status'] == 'success'
        assert 'predicted_class' in data
        assert data['model_name'] == 'default'

    def test_predict_batch_new_format(self, client):
        response = client.post(
            '/predict_batch',
            json={
                'data': [
                    {
                        'vibration_x': 44.9700689935,
                        'vibration_y': 90.0999391234,
                        'vibration_z': 10.2298092532,
                    },
                ]
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data['status'] == 'success'
        assert data['model_name'] == 'default'

    def test_predict_new_format_with_model_name(self, client, temp_config_file):
        client.post(
            '/models/register',
            json={
                'model_name': 'compat_test',
                'config_path': temp_config_file,
            },
        )
        response = client.post(
            '/predict',
            json={
                'data': {
                    'vibration_x': 45.2947443182,
                    'vibration_y': 91.0739650974,
                    'vibration_z': 10.2298092532,
                },
                'model_name': 'compat_test',
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data['status'] == 'success'
        assert data['model_name'] == 'compat_test'

    def test_predict_path_with_model_name(self, client, temp_config_file):
        client.post(
            '/models/register',
            json={
                'model_name': 'path_compat',
                'config_path': temp_config_file,
            },
        )
        response = client.post(
            '/predict_path',
            json={'model_name': 'path_compat'},
        )
        assert response.status_code == 200
        data = response.json()
        assert data['model_name'] == 'path_compat'


class TestModelRegistry:
    def test_singleton_instance(self):
        registry1 = ModelRegistry()
        registry2 = ModelRegistry()
        assert registry1 is registry2

    def test_register_model(self, temp_config_file):
        registry = ModelRegistry()
        registry.register_model(
            model_name='test_model',
            config_path=temp_config_file,
            description='Test model',
        )
        assert registry.model_exists('test_model')
        assert 'test_model' in registry.list_models()

    def test_register_duplicate_model(self, temp_config_file):
        registry = ModelRegistry()
        registry.register_model('test_dup', temp_config_file)
        registry.register_model('test_dup', temp_config_file)
        assert registry.model_exists('test_dup')

    def test_register_invalid_config_path(self):
        registry = ModelRegistry()
        with pytest.raises(InvalidConfigError):
            registry.register_model('invalid', '/nonexistent/path.jsonc')

    def test_get_pipeline(self, temp_config_file):
        registry = ModelRegistry()
        registry.register_model('test_pipeline', temp_config_file)
        pipeline = registry.get_pipeline('test_pipeline')
        assert pipeline is not None
        assert len(pipeline.steps) == 5

    def test_get_nonexistent_model(self):
        registry = ModelRegistry()
        with pytest.raises(ModelNotFoundError):
            registry.get_pipeline('nonexistent_model')

    def test_set_default_model(self, temp_config_file):
        registry = ModelRegistry()
        registry.register_model('new_default', temp_config_file)
        registry.set_default_model('new_default')
        assert registry.get_default_model_name() == 'new_default'

    def test_unregister_model(self, temp_config_file):
        registry = ModelRegistry()
        registry.register_model('to_delete', temp_config_file)
        assert registry.model_exists('to_delete')
        registry.unregister_model('to_delete')
        assert not registry.model_exists('to_delete')

    def test_unregister_default_model_fails(self, temp_config_file):
        registry = ModelRegistry()
        registry.register_model('keep_default', temp_config_file, is_default=True)
        with pytest.raises(ValueError):
            registry.unregister_model('keep_default')


class TestModelEndpoints:
    def test_list_models(self, client):
        response = client.get('/models')
        assert response.status_code == 200
        data = response.json()
        assert data['status'] == 'success'
        assert 'default_model' in data
        assert 'models' in data

    def test_register_model_endpoint(self, client, temp_config_file):
        response = client.post(
            '/models/register',
            json={
                'model_name': 'api_test_model',
                'config_path': temp_config_file,
                'description': 'API test model',
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data['status'] == 'success'
        assert data['model']['model_name'] == 'api_test_model'

    def test_register_model_invalid_config(self, client):
        response = client.post(
            '/models/register',
            json={
                'model_name': 'invalid_config',
                'config_path': '/nonexistent/path.jsonc',
            },
        )
        assert response.status_code == 400

    def test_set_default_model_endpoint(self, client, temp_config_file):
        client.post(
            '/models/register',
            json={
                'model_name': 'default_test',
                'config_path': temp_config_file,
            },
        )
        response = client.post('/models/default_test/set_default')
        assert response.status_code == 200
        data = response.json()
        assert data['default_model'] == 'default_test'

    def test_set_nonexistent_default(self, client):
        response = client.post('/models/nonexistent/set_default')
        assert response.status_code == 404


class TestPredictionWithModelSelection:
    def test_predict_with_nonexistent_model(self, client):
        response = client.post(
            '/predict',
            json={
                'data': {
                    'vibration_x': 45.2947443182,
                    'vibration_y': 91.0739650974,
                    'vibration_z': 10.2298092532,
                },
                'model_name': 'nonexistent_model',
            },
        )
        assert response.status_code == 404

    def test_predict_batch_with_model(self, client, temp_config_file):
        client.post(
            '/models/register',
            json={
                'model_name': 'batch_test',
                'config_path': temp_config_file,
            },
        )
        response = client.post(
            '/predict_batch',
            json={
                'data': [
                    {
                        'vibration_x': 44.9700689935,
                        'vibration_y': 90.0999391234,
                        'vibration_z': 10.2298092532,
                    }
                ],
                'model_name': 'batch_test',
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data['model_name'] == 'batch_test'


class TestProcessDataEndpoint:
    def test_process_data_with_file(self, client):
        csv_content = "vibration_x,vibration_y,vibration_z\n45.29,91.07,10.23\n"
        response = client.post(
            '/process_data',
            files={'file': ('test.csv', csv_content, 'text/csv')},
        )
        assert response.status_code == 200
        data = response.json()
        assert data['status'] == 'success'
        assert 'predictions' in data

    def test_process_data_with_model(self, client, temp_config_file):
        client.post(
            '/models/register',
            json={
                'model_name': 'process_test',
                'config_path': temp_config_file,
            },
        )
        csv_content = "vibration_x,vibration_y,vibration_z\n45.29,91.07,10.23\n"
        response = client.post(
            '/process_data?model_name=process_test',
            files={'file': ('test.csv', csv_content, 'text/csv')},
        )
        assert response.status_code == 200
        data = response.json()
        assert data['model_name'] == 'process_test'
