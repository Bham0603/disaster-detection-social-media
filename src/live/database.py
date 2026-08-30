import sqlite3
import os
import json
from datetime import datetime
from src.live.schema import parse_created_at

class LiveDatabase:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._mem_conn = None
        if self.db_path != ':memory:':
            os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self._init_db()

    def _get_conn(self):
        if self.db_path == ':memory:':
            if self._mem_conn is None:
                self._mem_conn = sqlite3.connect(self.db_path, check_same_thread=False)
            return self._mem_conn
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        with self._get_conn() as conn:
            c = conn.cursor()
            
            # Posts table
            c.execute('''
                CREATE TABLE IF NOT EXISTS posts (
                    id TEXT PRIMARY KEY,
                    source TEXT,
                    author TEXT,
                    text TEXT,
                    created_at TIMESTAMP,
                    language TEXT,
                    post_url TEXT,
                    media_urls TEXT,
                    is_repost BOOLEAN,
                    raw_payload TEXT
                )
            ''')
            
            # Incidents table
            c.execute('''
                CREATE TABLE IF NOT EXISTS incidents (
                    incident_id TEXT PRIMARY KEY,
                    representative_text TEXT,
                    primary_location TEXT,
                    severity_score REAL,
                    severity_level TEXT,
                    urgency_score REAL,
                    urgency_level TEXT,
                    confidence REAL,
                    post_count INTEGER,
                    humanitarian_category TEXT,
                    disaster_event TEXT,
                    first_seen_at TIMESTAMP,
                    last_activity_at TIMESTAMP,
                    status TEXT,
                    embedding BLOB,
                    country TEXT,
                    region TEXT,
                    latitude REAL,
                    longitude REAL,
                    locations_ranked TEXT,
                    location_confidence REAL
                )
            ''')
            
            # Auto-migrate missing columns for existing DBs
            columns_to_add = [
                ('country', 'TEXT'),
                ('region', 'TEXT'),
                ('latitude', 'REAL'),
                ('longitude', 'REAL'),
                ('locations_ranked', 'TEXT'),
                ('location_confidence', 'REAL'),
                ('severity_score', 'REAL'),
                ('urgency_score', 'REAL')
            ]
            for col, dtype in columns_to_add:
                try:
                    c.execute(f'ALTER TABLE incidents ADD COLUMN {col} {dtype}')
                except sqlite3.OperationalError:
                    pass
            conn.commit()
            
            # Incident-Posts mapping table
            c.execute('''
                CREATE TABLE IF NOT EXISTS incident_posts (
                    incident_id TEXT,
                    post_id TEXT,
                    PRIMARY KEY (incident_id, post_id),
                    FOREIGN KEY (incident_id) REFERENCES incidents(incident_id),
                    FOREIGN KEY (post_id) REFERENCES posts(id)
                )
            ''')
            
            conn.commit()

    def insert_post(self, post_data: dict) -> bool:
        """Insert normalized post. Returns True if inserted, False if duplicate."""
        try:
            with self._get_conn() as conn:
                c = conn.cursor()
                media_urls_json = json.dumps(post_data.get('media_urls', []))
                raw_payload_json = json.dumps(post_data.get('raw_payload_reference', {}))
                
                c.execute('''
                    INSERT INTO posts (id, source, author, text, created_at, language, post_url, media_urls, is_repost, raw_payload)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    post_data['post_id'],
                    post_data['source'],
                    post_data['author_id_or_handle'],
                    post_data['text'],
                    parse_created_at(post_data['created_at']).isoformat(),
                    post_data.get('language'),
                    post_data.get('post_url'),
                    media_urls_json,
                    post_data.get('is_repost', False),
                    raw_payload_json
                ))
                conn.commit()
                return True
        except sqlite3.IntegrityError:
            return False

    def insert_incident(self, incident: dict):
        with self._get_conn() as conn:
            c = conn.cursor()
            
            locs_ranked = incident.get('locations_ranked')
            if isinstance(locs_ranked, list) or isinstance(locs_ranked, dict):
                locs_ranked = json.dumps(locs_ranked)
                
            c.execute('''
                INSERT INTO incidents (
                    incident_id, representative_text, primary_location, severity_score, severity_level, 
                    urgency_score, urgency_level, confidence, post_count, humanitarian_category, 
                    disaster_event, first_seen_at, last_activity_at, status, embedding,
                    country, region, latitude, longitude, locations_ranked, location_confidence
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                incident['incident_id'],
                incident['representative_text'],
                incident.get('primary_location'),
                incident.get('severity_score'),
                incident['severity_level'],
                incident.get('urgency_score'),
                incident['urgency_level'],
                incident['confidence'],
                incident['post_count'],
                incident.get('humanitarian_category'),
                incident.get('disaster_event'),
                incident['first_seen_at'],
                incident['last_activity_at'],
                incident.get('status', 'ACTIVE'),
                incident.get('embedding'),
                incident.get('country'),
                incident.get('region'),
                incident.get('latitude'),
                incident.get('longitude'),
                locs_ranked,
                incident.get('location_confidence')
            ))
            conn.commit()

    def update_incident(self, incident: dict):
        with self._get_conn() as conn:
            c = conn.cursor()
            
            locs_ranked = incident.get('locations_ranked')
            if isinstance(locs_ranked, list) or isinstance(locs_ranked, dict):
                locs_ranked = json.dumps(locs_ranked)
                
            c.execute('''
                UPDATE incidents 
                SET representative_text=?, primary_location=?, severity_score=?, severity_level=?,
                    urgency_score=?, urgency_level=?, confidence=?, post_count=?, humanitarian_category=?,
                    disaster_event=?, last_activity_at=?, status=?, embedding=?,
                    country=?, region=?, latitude=?, longitude=?, locations_ranked=?, location_confidence=?
                WHERE incident_id=?
            ''', (
                incident['representative_text'],
                incident.get('primary_location'),
                incident.get('severity_score'),
                incident['severity_level'],
                incident.get('urgency_score'),
                incident['urgency_level'],
                incident['confidence'],
                incident['post_count'],
                incident.get('humanitarian_category'),
                incident.get('disaster_event'),
                incident['last_activity_at'],
                incident.get('status', 'ACTIVE'),
                incident.get('embedding'),
                incident.get('country'),
                incident.get('region'),
                incident.get('latitude'),
                incident.get('longitude'),
                locs_ranked,
                incident.get('location_confidence'),
                incident['incident_id']
            ))
            conn.commit()

    def add_post_to_incident(self, incident_id: str, post_id: str):
        try:
            with self._get_conn() as conn:
                c = conn.cursor()
                c.execute('INSERT INTO incident_posts (incident_id, post_id) VALUES (?, ?)', (incident_id, post_id))
                conn.commit()
        except sqlite3.IntegrityError:
            pass

    def get_active_incidents(self) -> list:
        with self._get_conn() as conn:
            conn.row_factory = sqlite3.Row
            c = conn.cursor()
            c.execute('SELECT * FROM incidents WHERE status = "ACTIVE"')
            return [dict(row) for row in c.fetchall()]

    def execute_query(self, query: str, params: tuple = ()) -> list:
        with self._get_conn() as conn:
            conn.row_factory = sqlite3.Row
            c = conn.cursor()
            c.execute(query, params)
            return [dict(row) for row in c.fetchall()]
