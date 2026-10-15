"""
The demo query catalogue.

Each query is a question a person might actually ask, paired with a scripted
plan of tool calls that answers it. The plan is a fallback: when a model is
configured the router chooses the tools itself, and the scripted plan is only
used when no API key is set, or when someone ticks "scripted" to guarantee a
demo runs the same way twice.

An argument written as "$0.location.lat" means "take it from step 0's result",
which is how a query gets geocoded before it is answered.

Every domain includes at least one question the agents should refuse. Watching
an agent decline to answer is the most useful thing an observer can see: it is
the difference between a system that knows its coverage and one that invents.
"""

DOMAINS = [{'id': 'public_transport',
  'name': 'Public Transport',
  'blurb': '13,098 stops and 926 routes from the Translink South East Queensland GTFS feed.'}]

QUERIES = [{'id': 'pt-next-arrival',
  'domain': 'public_transport',
  'text': 'When does the next 700 reach Burleigh Heads station, and how much should I trust that '
          'time?',
  'why': "The reliability question a timetable cannot answer. The agent returns the operator's "
         'live prediction plus p50/p90 from nine days of observed prediction drift, and a '
         'stability score saying how much the feed is currently rewriting this route.',
  'plan': [{'agent': 'public_transport',
            'tool': 'get_arrival_prediction',
            'arguments': {'stop_id': 'Burleigh Heads station', 'route': '700'}}]},
 {'id': 'pt-uq-m2',
  'domain': 'public_transport',
  'text': 'Is the M2 at UQ Lakes running predictably right now?',
  'why': 'Outside service hours this returns an honest no_upcoming_arrivals rather than an '
         'invented time - refusals are correct answers. In service, the stability field shows '
         'whether predictions are settled or churning.',
  'plan': [{'agent': 'public_transport',
            'tool': 'get_arrival_prediction',
            'arguments': {'stop_id': '11501', 'route': 'M2'}}]},
 {'id': 'pt-unknown-route',
  'domain': 'public_transport',
  'text': 'When is the next route 999X bus at UQ Lakes?',
  'why': 'No such SEQ bus route. The agent checks both the live feed and the observation archive, '
         'finds neither knows it, and declines with a structured out_of_scope instead of guessing.',
  'plan': [{'agent': 'public_transport',
            'tool': 'get_arrival_prediction',
            'arguments': {'stop_id': '11501', 'route': '999X'}}]},
 {'id': 'pt-journey',
  'domain': 'public_transport',
  'text': 'How do I get from UQ Lakes to Roma Street station right now?',
  'why': 'RAPTOR routing over the live timetable index: the Pareto set over arrival time and '
         'transfers, so a direct-but-slower and a change-but-faster option can both appear. '
         'Scheduled times - the reliability tools say how much to trust them.',
  'plan': [{'agent': 'public_transport',
            'tool': 'plan_journey',
            'arguments': {'origin': 'UQ Lakes',
                          'destination': 'Roma Street station',
                          'departure_time': ''}}]},
 {'id': 'pt-feasibility',
  'domain': 'public_transport',
  'text': 'Can I make it from UQ Lakes to Roma Street station by 9am, and how sure is that?',
  'why': 'The question a timetable cannot answer. The latest scheduled connection is Monte '
         'Carlo-simulated against nine days of GPS-observed delays; a tight transfer that looks '
         'fine on paper often carries most of the risk, and leaving five minutes earlier can '
         'double the success probability.',
  'plan': [{'agent': 'public_transport',
            'tool': 'assess_journey_feasibility',
            'arguments': {'origin': 'UQ Lakes',
                          'destination': 'Roma Street station',
                          'arrival_deadline': '09:00'}}]},
 {'id': 'pt-strike',
  'domain': 'public_transport',
  'text': 'Is any industrial action or planned disruption affecting the network right now?',
  'why': 'Live operator data with enumerated causes - the feed currently carries STRIKE notices '
         'alongside construction and maintenance. Nothing here can be scripted or cached: the '
         'answer is whatever Translink has published this minute.',
  'plan': [{'agent': 'public_transport', 'tool': 'check_service_alerts', 'arguments': {}}]}]


def by_id(query_id: str) -> dict | None:
    return next((q for q in QUERIES if q["id"] == query_id), None)
