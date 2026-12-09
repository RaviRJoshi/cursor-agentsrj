from agents import Agent, Runner, handoff

# Specialist agents
billing_agent = Agent(
    name="Billing Specialist",
    instructions="Handle billing questions only.",
    model="gpt-4o-mini",
)

tech_agent = Agent(
    name="Tech Support",
    instructions="Handle technical issues only.",
    model="gpt-4o-mini",
)

# Triage agent with handoffs
triage_agent = Agent(
    name="Triage",
    instructions="Route to billing or tech support based on query.",
    model="gpt-4o-mini",
    handoffs=[
        handoff(billing_agent),
        handoff(tech_agent),
    ],
)


# 3. Run agent
result = Runner.run_sync(agent, "Can you halp me with a tech issue?")
print(result.final_output)