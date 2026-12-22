"""Small but complete example of using Pydantic AI to build a support agent for a bank.

Run with:

    uv run -m pydantic_ai_examples.bank_support
"""

import os
import sqlite3
from dataclasses import dataclass

from anthropic import AsyncAnthropic
from pydantic import BaseModel

from pydantic_ai import Agent, RunContext, ToolOutput
from pydantic_ai.capabilities import Caching
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.anthropic import AnthropicProvider


@dataclass
class DatabaseConn:
    """A wrapper over the SQLite connection."""

    sqlite_conn: sqlite3.Connection

    async def customer_name(self, *, id: int) -> str | None:
        res = cur.execute('SELECT name FROM customers WHERE id=?', (id,))
        row = res.fetchone()
        if row:
            return row[0]
        return None

    async def customer_balance(self, *, id: int) -> float:
        res = cur.execute('SELECT balance FROM customers WHERE id=?', (id,))
        row = res.fetchone()
        if row:
            return row[0]
        else:
            raise ValueError('Customer not found')


@dataclass
class SupportDependencies:
    customer_id: int
    db: DatabaseConn


class SupportOutput(BaseModel):
    support_advice: str
    """Advice returned to the customer"""
    block_card: bool
    """Whether to block their card or not"""
    risk: int
    """Risk level of query"""


# support_agent = Agent(
#     'google:gemini-3.5-flash-lite',
#     deps_type=SupportDependencies,
#     output_type=SupportOutput,
#     instructions=(
#         'You are a support agent in our bank, give the '
#         'customer support and judge the risk level of their query. '
#         "Reply using the customer's name."
#     ),
#     capabilities=[Caching()],
# )

ANTHROPIC_PROXY_BASE_URL = os.environ['ANTHROPIC_PROXY_BASE_URL']

client = AsyncAnthropic(
    base_url=ANTHROPIC_PROXY_BASE_URL,
    api_key='unused',
    default_headers={
        'Authorization': f'Bearer {os.environ["ANTHROPIC_LOCAL_PROXY_KEY"]}'
    },
)
model = AnthropicModel(
    'claude-sonnet-5-5',
    provider=AnthropicProvider(anthropic_client=client),
)

support_agent = Agent(
    model,
    deps_type=SupportDependencies,
    output_type=ToolOutput(SupportOutput),
    instructions=(
        'You are a support agent in our bank, give the '
        'customer support and judge the risk level of their query. '
        "Reply using the customer's name."
    ),
    capabilities=[Caching()],
)


@support_agent.instructions
async def add_customer_name(ctx: RunContext[SupportDependencies]) -> str:
    customer_name = await ctx.deps.db.customer_name(id=ctx.deps.customer_id)
    return f"The customer's name is {customer_name!r}"


@support_agent.tool
async def customer_balance(ctx: RunContext[SupportDependencies]) -> str:
    """Returns the customer's current account balance."""
    balance = await ctx.deps.db.customer_balance(
        id=ctx.deps.customer_id,
    )
    return f'${balance:.2f}'


@support_agent.tool
async def customer_active_accounts_number(ctx: RunContext[SupportDependencies]) -> int:
    """Returns number of active accounts of the customer."""
    return 2


if __name__ == '__main__':
    with sqlite3.connect(':memory:') as con:
        cur = con.cursor()
        cur.execute('CREATE TABLE customers(id, name, balance)')
        cur.execute("""
            INSERT INTO customers VALUES
                (123, 'John', 123.45)
        """)
        con.commit()

        deps = SupportDependencies(customer_id=123, db=DatabaseConn(sqlite_conn=con))
        result = support_agent.run_sync('What is my balance?', deps=deps)
        print(result.output)
        # """
        # support_advice='Hello John, your current account balance, including pending transactions, is $123.45.' block_card=False risk=1
        # """

        result = support_agent.run_sync('I just lost my card!', deps=deps)
        print(result.output)
        # """
        # support_advice="I'm sorry to hear that, John. We are temporarily blocking your card to prevent unauthorized transactions." block_card=True risk=8
        # """
        result = support_agent.run_sync(
            'How many active accounts do I have?', deps=deps
        )
        print(result.output)
