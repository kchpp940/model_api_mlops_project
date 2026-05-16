from typing import List, Optional, Tuple, Union


def parse_predict_request(json_data: dict) -> Tuple[dict, Optional[str]]:
    if 'data' in json_data:
        return json_data['data'], json_data.get('model_name')
    return json_data, None


def parse_predict_batch_request(
    json_data: Union[list, dict],
) -> Tuple[List[dict], Optional[str]]:
    if isinstance(json_data, list):
        return json_data, None
    if isinstance(json_data, dict) and 'data' in json_data:
        return json_data['data'], json_data.get('model_name')
    raise ValueError(
        "Invalid request format. Expected a list of data records or an object with 'data' field."
    )


def parse_predict_path_request(
    json_data: Optional[dict],
) -> Optional[str]:
    if json_data is None:
        return None
    return json_data.get('model_name')
