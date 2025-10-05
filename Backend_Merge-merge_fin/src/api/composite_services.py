"""
Services để combine multiple API endpoints together.
"""

from src.core.tiering.utils.filter_companies import filter_companies_only


class CompositeScoreService:
    """
    Service kết hợp /classify/companies và /score endpoint.
    Nếu input chưa có cluster_label thì tự động classify trước khi score.
    """

    def __init__(self, classify_route_func, score_service):
        self.classify_companies = classify_route_func
        self.score_service = score_service

    def process_request(self, request_data):
        """
        Xử lý request cho /score endpoint:
        - Phát hiện xem cần classify không
        - Nếu cần thì gọi /classify/companies tự động
        - Filter metadata và gọi score service
        """
        companies = request_data.get("companies", [])

        # Check classification need with fixed logic
        needs_classify = self._needs_classification(companies)

        if needs_classify:
            from flask import g, request as flask_request

            # Store original request data
            original_request_data = flask_request.get_json(silent=True)

            try:
                # Temporarily replace request data for classification
                g._temp_request_data = request_data

                # Mock the request.get_json to return our data
                original_get_json = flask_request.get_json
                flask_request.get_json = lambda silent=True: g._temp_request_data

                # Call classify với context phù hợp
                classify_response = self.classify_companies()
                if hasattr(classify_response, 'get_json'):
                    classified = classify_response.get_json()
                else:
                    classified = classify_response

                filtered = filter_companies_only(classified)
                companies = filtered.get("companies", [])

            finally:
                # Restore original request data và method
                flask_request.get_json = original_get_json
                if hasattr(g, '_temp_request_data'):
                    delattr(g, '_temp_request_data')

        return self.score_service.score_companies(companies)

    def _needs_classification(self, companies):
        """Kiểm tra xem companies đã có cluster_label hợp lệ chưa"""
        for company in companies:
            if not isinstance(company, dict):
                continue
            cluster_label = company.get("cluster_label")
            # Nếu chưa có hoặc không phải số, cần classify
            if cluster_label is None or not isinstance(cluster_label, (int, float)):
                return True
            # Nếu có giá trị số hợp lệ (bao gồm 0), không cần classify
        return False
