import time
import logging

logger = logging.getLogger(__name__)

class MockBankingAPI:
    """
    Имитационный клиент для вызова банковских API (АБС/CRM).
    В будущем методы этого класса можно заменить на реальные HTTP-запросы (requests.post)
    с авторизацией по OAuth 2.0 / JWT, как того требует ТЗ.
    """
    
    def __init__(self, token: str = "mock_token_12345"):
        self.token = token
        self.base_url = "https://api.mock-bank.local/v1"
        
    def _simulate_network(self, ms: int = 1000):
        """Имитация задержки сети для реалистичности UX."""
        time.sleep(ms / 1000.0)

    def get_balance(self, account_id: str) -> dict:
        """Возвращает баланс по счету."""
        logger.info(f"[Banking API] Запрос баланса для счета {account_id}")
        self._simulate_network(800)
        
        # Имитация ошибки, если счет не передан
        if not account_id:
            return {"error": "Не указан номер счета", "code": 400}
            
        return {
            "status": "success",
            "data": {
                "balance": 15000.50,
                "currency": "RUB",
                "account": "**** 1234"
            }
        }

    def get_transaction_history(self, account_id: str, limit: int = 5) -> dict:
        """Возвращает историю последних операций."""
        logger.info(f"[Banking API] Запрос истории операций (лимит: {limit})")
        self._simulate_network(1200)
        
        return {
            "status": "success",
            "data": {
                "transactions": [
                    {"date": "2026-12-01", "amount": -1500.0, "description": "Оплата в магазине", "category": "Супермаркеты"},
                    {"date": "2026-11-30", "amount": 5000.0, "description": "Зачисление зарплаты", "category": "Доходы"},
                    {"date": "2026-11-28", "amount": -350.0, "description": "Кофейня", "category": "Рестораны"},
                    {"date": "2026-11-27", "amount": -1200.0, "description": "АЗС Лукойл", "category": "Транспорт"},
                    {"date": "2026-11-25", "amount": -900.0, "description": "Аптека", "category": "Здоровье"}
                ]
            }
        }

    def block_card(self, card_id: str) -> dict:
        """Блокирует банковскую карту."""
        logger.info(f"[Banking API] Запрос на блокировку карты {card_id}")
        self._simulate_network(1500)
        
        return {
            "status": "success",
            "message": f"Карта {card_id or '**** 1234'} успешно заблокирована. Для разблокировки обратитесь в отделение банка."
        }