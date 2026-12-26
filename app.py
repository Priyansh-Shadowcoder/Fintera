from flask import session
from flask import Flask, render_template, request, redirect, url_for, flash, make_response, jsonify, send_from_directory
from datetime import datetime, timezone
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
import google.cloud.firestore
import pandas as pd
import google.cloud.firestore_v1.aggregation
import os
import json
from dotenv import load_dotenv
load_dotenv()
import smtplib
from email.message import EmailMessage
from firebase_admin import credentials
from google.oauth2 import service_account
import firebase_admin
from werkzeug.security import generate_password_hash, check_password_hash
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import requests

app = Flask(__name__)
FLASK_SECRET_KEY = os.getenv('FLASK_SECRET_KEY')
if not FLASK_SECRET_KEY:
    raise RuntimeError("FLASK_SECRET_KEY is not configured.")
app.config['SECRET_KEY'] = FLASK_SECRET_KEY

sendermail = os.getenv('MAIL_USERNAME')
senderpass = os.getenv('MAIL_PASSWORD')
receiver = os.getenv('RECEIVING_EMAIL')

# Firebase credentials are supplied through the hosting provider's secret environment variable.
# Never commit a Firebase service-account JSON file to source control.
db = None
firebase_service_account_json = os.getenv('FIREBASE_SERVICE_ACCOUNT_JSON')
if firebase_service_account_json:
    try:
        service_account_info = json.loads(firebase_service_account_json)
        firebase_cred = credentials.Certificate(service_account_info)
        if not firebase_admin._apps:
            firebase_admin.initialize_app(firebase_cred)
        firestore_creds = service_account.Credentials.from_service_account_info(service_account_info)
        db = google.cloud.firestore.Client(
            project=service_account_info.get('project_id'),
            credentials=firestore_creds
        )
        print("Firestore client initialized successfully.")
    except Exception as e:
        print(f"Error initializing Firebase/Firestore: {type(e).__name__}: {e}")
else:
    print("FIREBASE_SERVICE_ACCOUNT_JSON is not configured; database features are unavailable.")


login = LoginManager()
login.init_app(app)
login.login_view = 'log'
login.login_message = "You must be logged in to access this page."

class User(UserMixin):
    
    def __init__(self, user_id, user_data):
        self.id = user_id  
        self.user_data = user_data

    def get_id(self):
        return str(self.id)
    
    @property
    def password(self):
        # Good practice: The password should never be stored in plaintext. 
        # For a production app, use a secure hash function (e.g., bcrypt)
        return self.user_data.get('Password')

    @property
    def email(self):
        return self.user_data.get('Email')
    
    @property
    def contact(self):
        return self.user_data.get('Contact')


class AdminUser(UserMixin):

    def __init__(self, admin_id, admin_data):
        self.id = admin_id
        self.admin_data = admin_data

    def get_id(self):
        return str(self.id)

    @property
    def email(self):
        return self.admin_data.get('Email')

    @property
    def role(self):
        return self.admin_data.get('Role', 'admin')

def train_user_behavior_clusters(user_statistics):

    if not user_statistics:
        return [], None, {}

    # ==========================================
    # BUILD POPULATION ML DATASET
    # ==========================================

    feature_rows = []

    for user in user_statistics:

        income = float(
            user.get('income', 0) or 0
        )

        expenses = float(
            user.get('expenses', 0) or 0
        )

        savings = float(
            user.get('savings', 0) or 0
        )

        savings_rate = float(
            user.get('savings_rate', 0) or 0
        )

        transaction_count = int(
            user.get('transactions', 0) or 0
        )

        goal_count = int(
            user.get('goals', 0) or 0
        )

        # Average amount spent per transaction
        if transaction_count > 0:
            average_transaction = (
                expenses / transaction_count
            )
        else:
            average_transaction = 0

        # Percentage of income consumed by expenses
        if income > 0:
            expense_ratio = (
                expenses / income
            ) * 100
        else:
            expense_ratio = 0

        feature_rows.append({

            'user_id': user['user_id'],

            'income': income,

            'expenses': expenses,

            'savings': savings,

            'savings_rate': savings_rate,

            'transaction_count':
                transaction_count,

            'goal_count':
                goal_count,

            'average_transaction':
                average_transaction,

            'expense_ratio':
                expense_ratio
        })

    # ==========================================
    # CREATE DATAFRAME
    # ==========================================

    df = pd.DataFrame(feature_rows)

    # ==========================================
    # ML FEATURES
    # ==========================================

    feature_columns = [

        'income',

        'expenses',

        'savings',

        'savings_rate',

        'transaction_count',

        'goal_count',

        'average_transaction',

        'expense_ratio'

    ]

    X = df[feature_columns].copy()

    X = X.apply(
        pd.to_numeric,
        errors='coerce'
    ).fillna(0)

    # ==========================================
    # MINIMUM DATA CHECK
    # ==========================================

    if len(df) < 4:

        for user in user_statistics:

            user['cluster'] = None

            user['cluster_name'] = (
                'Not enough data'
            )

        return user_statistics, df, {}

    # ==========================================
    # STANDARDIZATION
    # ==========================================

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    # ==========================================
    # K-MEANS
    # ==========================================

    kmeans = KMeans(

        n_clusters=4,

        random_state=42,

        n_init=10

    )

    df['cluster'] = kmeans.fit_predict(
        X_scaled
    )

    # ==========================================
    # CLUSTER CENTROIDS
    # ==========================================

    centroids_scaled = (
        kmeans.cluster_centers_
    )

    centroids_original = (
        scaler.inverse_transform(
            centroids_scaled
        )
    )

    centroid_df = pd.DataFrame(

        centroids_original,

        columns=feature_columns

    )

    centroid_df['cluster'] = range(4)

    # ==========================================
    # FIND CLUSTERS BY BEHAVIOUR
    # ==========================================

    sorted_by_savings = (

        centroid_df
        .sort_values(
            'savings_rate'
        )
        ['cluster']
        .tolist()

    )

    # Lowest savings behaviour
    financially_stressed_cluster = (
        sorted_by_savings[0]
    )

    # Highest savings behaviour
    high_saver_cluster = (
        sorted_by_savings[-1]
    )

    middle_clusters = (
        sorted_by_savings[1:-1]
    )

    # Among the middle groups,
    # the one with higher expense ratio
    # represents higher spending behaviour.

    if len(middle_clusters) == 2:

        middle_data = centroid_df[
            centroid_df['cluster'].isin(
                middle_clusters
            )
        ]

        high_spending_cluster = int(
            middle_data
            .sort_values(
                'expense_ratio',
                ascending=False
            )
            .iloc[0]['cluster']
        )

        balanced_cluster = int(
            middle_data
            .sort_values(
                'expense_ratio',
                ascending=False
            )
            .iloc[1]['cluster']
        )

    else:

        high_spending_cluster = (
            middle_clusters[0]
        )

        balanced_cluster = (
            middle_clusters[-1]
        )

    # ==========================================
    # BEHAVIOURAL NAMES
    # ==========================================

    cluster_names = {

        financially_stressed_cluster:
            'Financially Stressed',

        high_spending_cluster:
            'High Spending',

        balanced_cluster:
            'Balanced',

        high_saver_cluster:
            'High Saver'

    }

    # ==========================================
    # ASSIGN CLUSTER TO EVERY USER
    # ==========================================

    for user in user_statistics:

        matching_rows = df[
            df['user_id'] ==
            user['user_id']
        ]

        if matching_rows.empty:
            continue

        cluster_id = int(
            matching_rows.iloc[0]['cluster']
        )

        user['cluster'] = cluster_id

        user['cluster_name'] = (
            cluster_names.get(
                cluster_id,
                'Unknown'
            )
        )

    # ==========================================
    # CLUSTER SUMMARY
    # ==========================================

    cluster_summary = {}

    for cluster_id in range(4):

        row = centroid_df[
            centroid_df['cluster'] ==
            cluster_id
        ].iloc[0]

        cluster_summary[cluster_id] = {

            'name':
                cluster_names.get(
                    cluster_id,
                    'Unknown'
                ),

            'income':
                round(
                    row['income'],
                    2
                ),

            'expenses':
                round(
                    row['expenses'],
                    2
                ),

            'savings':
                round(
                    row['savings'],
                    2
                ),

            'savings_rate':
                round(
                    row['savings_rate'],
                    1
                ),

            'transactions':
                round(
                    row['transaction_count'],
                    1
                ),

            'goals':
                round(
                    row['goal_count'],
                    1
                ),

            'average_transaction':
                round(
                    row['average_transaction'],
                    2
                ),

            'expense_ratio':
                round(
                    row['expense_ratio'],
                    1
                )
        }

    return (
        user_statistics,
        df,
        cluster_summary
    )


def get_similar_user_insights(current_user_id):

    # ==========================================================
    # DEFAULT RESPONSE
    # ==========================================================

    default_result = {

        'cluster_name': 'Unknown',

        'similar_users': 0,

        'average_income': 0,

        'average_expenses': 0,

        'average_savings': 0,

        'average_savings_rate': 0,

        'average_transactions': 0,

        'average_goals': 0,

        'insight':
            'Not enough population data yet.'

    }

    if not db:
        return default_result

    try:

        # ======================================================
        # GET ALL FINTERA USERS
        # ======================================================

        users_ref = db.collection('users')

        user_documents = users_ref.stream()

        population_statistics = []

        # ======================================================
        # BUILD FINANCIAL PROFILE FOR EVERY USER
        # ======================================================

        for user_doc in user_documents:

            user_id = user_doc.id

            user_ref = users_ref.document(
                user_id
            )

            # ----------------------------------------------
            # INCOME
            # ----------------------------------------------

            income = 0

            for fund_doc in (
                user_ref
                .collection('funds')
                .stream()
            ):

                data = fund_doc.to_dict()

                try:

                    income += float(
                        data.get(
                            'Amount',
                            0
                        ) or 0
                    )

                except (
                    ValueError,
                    TypeError
                ):

                    continue

            # ----------------------------------------------
            # EXPENSES
            # ----------------------------------------------

            expenses = 0

            transaction_count = 0

            for transaction_doc in (
                user_ref
                .collection('transactions')
                .stream()
            ):

                data = transaction_doc.to_dict()

                try:

                    expenses += float(
                        data.get(
                            'Amount',
                            0
                        ) or 0
                    )

                except (
                    ValueError,
                    TypeError
                ):

                    continue

                transaction_count += 1

            # ----------------------------------------------
            # GOALS
            # ----------------------------------------------

            goal_count = 0

            for goal_doc in (
                user_ref
                .collection('goals')
                .stream()
            ):

                goal_count += 1

            # ----------------------------------------------
            # SAVINGS
            # ----------------------------------------------

            savings = (
                income -
                expenses
            )

            if income > 0:

                savings_rate = (
                    savings /
                    income
                ) * 100

            else:

                savings_rate = 0

            population_statistics.append({

                'user_id':
                    user_id,

                'income':
                    round(
                        income,
                        2
                    ),

                'expenses':
                    round(
                        expenses,
                        2
                    ),

                'savings':
                    round(
                        savings,
                        2
                    ),

                'savings_rate':
                    round(
                        savings_rate,
                        1
                    ),

                'transactions':
                    transaction_count,

                'goals':
                    goal_count

            })

        # ======================================================
        # NEED AT LEAST 4 USERS FOR K-MEANS
        # ======================================================

        if len(population_statistics) < 4:

            return default_result

        # ======================================================
        # RUN SAME POPULATION K-MEANS
        # ======================================================

        (
            population_statistics,
            ml_dataset,
            cluster_summary
        ) = train_user_behavior_clusters(
            population_statistics
        )

        # ======================================================
        # FIND CURRENT USER
        # ======================================================

        current_user = None

        for user in population_statistics:

            if user['user_id'] == current_user_id:

                current_user = user

                break

        if not current_user:

            return default_result

        current_cluster = (
            current_user.get(
                'cluster'
            )
        )

        current_cluster_name = (
            current_user.get(
                'cluster_name',
                'Unknown'
            )
        )

        if current_cluster is None:

            return default_result

        # ======================================================
        # FIND USERS IN SAME CLUSTER
        # ======================================================

        similar_users = []

        for user in population_statistics:

            if (
                user['user_id'] != current_user_id
                and
                user.get('cluster') ==
                current_cluster
            ):

                similar_users.append(user)

        # ======================================================
        # NO SIMILAR USERS
        # ======================================================

        if not similar_users:

            return {

                'cluster_name':
                    current_cluster_name,

                'similar_users':
                    0,

                'average_income':
                    0,

                'average_expenses':
                    0,

                'average_savings':
                    0,

                'average_savings_rate':
                    0,

                'average_transactions':
                    0,

                'average_goals':
                    0,

                'insight':
                    (
                        'You currently have no other '
                        'users in your behavioural group. '
                        'As more users join Fintera, '
                        'this comparison will become '
                        'more informative.'
                    )

            }

        # ======================================================
        # CALCULATE SIMILAR USER AVERAGES
        # ======================================================

        count = len(similar_users)

        average_income = (
            sum(
                user['income']
                for user in similar_users
            ) / count
        )

        average_expenses = (
            sum(
                user['expenses']
                for user in similar_users
            ) / count
        )

        average_savings = (
            sum(
                user['savings']
                for user in similar_users
            ) / count
        )

        average_savings_rate = (
            sum(
                user['savings_rate']
                for user in similar_users
            ) / count
        )

        average_transactions = (
            sum(
                user['transactions']
                for user in similar_users
            ) / count
        )

        average_goals = (
            sum(
                user['goals']
                for user in similar_users
            ) / count
        )

        # ======================================================
        # GENERATE INSIGHT
        # ======================================================

        insight = (

            f'You belong to the '
            f'{current_cluster_name} group. '

            f'There are {count} other users '
            f'with similar financial behaviour. '

            f'Their average savings rate is '
            f'{average_savings_rate:.1f}%.'

        )

        return {

            'cluster_name':
                current_cluster_name,

            'similar_users':
                count,

            'average_income':
                round(
                    average_income,
                    2
                ),

            'average_expenses':
                round(
                    average_expenses,
                    2
                ),

            'average_savings':
                round(
                    average_savings,
                    2
                ),

            'average_savings_rate':
                round(
                    average_savings_rate,
                    1
                ),

            'average_transactions':
                round(
                    average_transactions,
                    1
                ),

            'average_goals':
                round(
                    average_goals,
                    1
                ),

            'insight':
                insight

        }

    except Exception as e:

        print(
            'Similar user analysis error:',
            type(e).__name__,
            e
        )

        return default_result


# ==========================================================
# FINTERA AI - PERSONALIZED RECOMMENDATION ENGINE
# ==========================================================

def generate_financial_recommendations(
    financial_health,
    similar_user_insights,
    budgets,
    goals,
    transactions,
    funds
):

    recommendations = []

    # ======================================================
    # BASIC VALUES
    # ======================================================

    health_score = float(
        financial_health.get(
            'score',
            0
        ) or 0
    )

    savings_rate = float(
        financial_health.get(
            'savings_rate',
            0
        ) or 0
    )

    budget_score = float(
        financial_health.get(
            'budget_score',
            100
        ) or 100
    )

    goal_score = float(
        financial_health.get(
            'goal_score',
            0
        ) or 0
    )

    spending_stability = float(
        financial_health.get(
            'spending_stability',
            100
        ) or 100
    )

    cluster_name = (
        similar_user_insights.get(
            'cluster_name',
            'Unknown'
        )
    )

    similar_users = int(
        similar_user_insights.get(
            'similar_users',
            0
        ) or 0
    )

    similar_savings_rate = float(
        similar_user_insights.get(
            'average_savings_rate',
            0
        ) or 0
    )

    # ======================================================
    # 1. SAVINGS RECOMMENDATION
    # ======================================================

    if savings_rate < 10:

        recommendations.append({

            'type': 'Savings',

            'priority': 'High',

            'icon': 'bi-piggy-bank-fill',

            'title':
                'Focus on building your savings',

            'message':
                (
                    'Your current savings rate is '
                    f'{savings_rate:.1f}%. '
                    'Try gradually increasing the '
                    'amount you save from each income '
                    'cycle.'
                )

        })

    elif savings_rate < 30:

        recommendations.append({

            'type': 'Savings',

            'priority': 'Medium',

            'icon': 'bi-piggy-bank-fill',

            'title':
                'Strengthen your savings rate',

            'message':
                (
                    f'You are currently saving '
                    f'{savings_rate:.1f}% of your income. '
                    'Consider gradually increasing '
                    'your savings contribution.'
                )

        })

    else:

        recommendations.append({

            'type': 'Savings',

            'priority': 'Low',

            'icon': 'bi-check-circle-fill',

            'title':
                'Maintain your savings discipline',

            'message':
                (
                    f'Your savings rate is '
                    f'{savings_rate:.1f}%. '
                    'Continue maintaining this '
                    'saving behaviour.'
                )

        })

    # ======================================================
    # 2. BUDGET RECOMMENDATION
    # ======================================================

    if budget_score < 40:

        recommendations.append({

            'type': 'Budget',

            'priority': 'High',

            'icon': 'bi-wallet2',

            'title':
                'Review your budgets',

            'message':
                (
                    'Your current budget utilisation '
                    'indicates that some spending areas '
                    'may need attention. Review your '
                    'highest-spending categories.'
                )

        })

    elif budget_score < 70:

        recommendations.append({

            'type': 'Budget',

            'priority': 'Medium',

            'icon': 'bi-wallet2',

            'title':
                'Monitor your budget usage',

            'message':
                (
                    'Some of your budget capacity is '
                    'being used significantly. Keep '
                    'monitoring category-level spending.'
                )

        })

    else:

        recommendations.append({

            'type': 'Budget',

            'priority': 'Low',

            'icon': 'bi-check-circle-fill',

            'title':
                'Your budget behaviour is healthy',

            'message':
                (
                    'Your current spending appears '
                    'to be reasonably aligned with '
                    'your budgets.'
                )

        })

    # ======================================================
    # 3. SPENDING STABILITY
    # ======================================================

    if spending_stability < 40:

        recommendations.append({

            'type': 'Spending',

            'priority': 'High',

            'icon': 'bi-graph-down',

            'title':
                'Make your spending more consistent',

            'message':
                (
                    'Your spending varies considerably '
                    'between transactions. Reviewing '
                    'large or irregular expenses may '
                    'help improve financial stability.'
                )

        })

    elif spending_stability < 70:

        recommendations.append({

            'type': 'Spending',

            'priority': 'Medium',

            'icon': 'bi-bar-chart-line',

            'title':
                'Monitor spending variation',

            'message':
                (
                    'Your spending shows some variation. '
                    'Continue monitoring unusual or '
                    'larger-than-usual expenses.'
                )

        })

    # ======================================================
    # 4. GOAL RECOMMENDATION
    # ======================================================

    if not goals:

        recommendations.append({

            'type': 'Goals',

            'priority': 'Medium',

            'icon': 'bi-bullseye',

            'title':
                'Create a financial goal',

            'message':
                (
                    'You currently have no financial '
                    'goals recorded. Consider creating '
                    'a measurable savings goal.'
                )

        })

    elif goal_score < 40:

        recommendations.append({

            'type': 'Goals',

            'priority': 'Medium',

            'icon': 'bi-bullseye',

            'title':
                'Increase progress toward your goals',

            'message':
                (
                    'Your current goal progress is '
                    f'{goal_score:.1f}%. Consider '
                    'allocating a regular amount toward '
                    'your financial goals.'
                )

        })

    else:

        recommendations.append({

            'type': 'Goals',

            'priority': 'Low',

            'icon': 'bi-check-circle-fill',

            'title':
                'Continue progressing toward your goals',

            'message':
                (
                    'Your financial goals are making '
                    'progress. Continue contributing '
                    'regularly.'
                )

        })

    # ======================================================
    # 5. SIMILAR USER INSIGHT
    # ======================================================

    if similar_users > 0:

        if similar_savings_rate > savings_rate:

            recommendations.append({

                'type': 'Peer Insight',

                'priority': 'Medium',

                'icon': 'bi-people-fill',

                'title':
                    'Your behavioural group saves more',

                'message':
                    (
                        f'Users in your {cluster_name} '
                        f'group currently have an average '
                        f'savings rate of '
                        f'{similar_savings_rate:.1f}%, '
                        f'compared with your '
                        f'{savings_rate:.1f}%. '
                        'This can be used as a reference '
                        'for improving your savings '
                        'behaviour.'
                    )

            })

        else:

            recommendations.append({

                'type': 'Peer Insight',

                'priority': 'Low',

                'icon': 'bi-people-fill',

                'title':
                    'Your behaviour is aligned with your group',

                'message':
                    (
                        f'Your financial behaviour is '
                        f'currently aligned with the '
                        f'{cluster_name} group.'
                    )

            })

    # ======================================================
    # 6. CLUSTER-SPECIFIC RECOMMENDATION
    # ======================================================

    if cluster_name == 'High Saver':

        recommendations.append({

            'type': 'Behaviour',

            'priority': 'Low',

            'icon': 'bi-star-fill',

            'title':
                'Preserve your strong saving behaviour',

            'message':
                (
                    'Your current financial behaviour '
                    'places you in the High Saver group. '
                    'Continue maintaining disciplined '
                    'saving and goal-oriented spending.'
                )

        })

    elif cluster_name == 'High Spending':

        recommendations.append({

            'type': 'Behaviour',

            'priority': 'Medium',

            'icon': 'bi-cart-fill',

            'title':
                'Review discretionary spending',

            'message':
                (
                    'Your behavioural profile indicates '
                    'relatively high spending. Reviewing '
                    'discretionary expenses may help '
                    'improve your savings capacity.'
                )

        })

    elif cluster_name == 'Financially Stressed':

        recommendations.append({

            'type': 'Behaviour',

            'priority': 'High',

            'icon': 'bi-exclamation-triangle-fill',

            'title':
                'Prioritize financial stability',

            'message':
                (
                    'Your current financial behaviour '
                    'shows pressure between income and '
                    'expenses. Focus first on controlling '
                    'essential spending and improving '
                    'cash-flow stability.'
                )

        })

    elif cluster_name == 'Balanced':

        recommendations.append({

            'type': 'Behaviour',

            'priority': 'Low',

            'icon': 'bi-activity',

            'title':
                'Maintain your financial balance',

            'message':
                (
                    'Your current behaviour falls within '
                    'the Balanced group. Continue '
                    'monitoring savings, spending and '
                    'financial goals.'
                )

        })

    # ======================================================
    # RETURN RESULT
    # ======================================================

    return recommendations


# ==========================================================
# FINTERA AI - FINANCIAL RISK PROFILING ENGINE
# ==========================================================

def calculate_risk_profile(
    financial_health,
    similar_user_insights
):

    # ------------------------------------------------------
    # GET FINANCIAL HEALTH FEATURES
    # ------------------------------------------------------

    health_score = float(
        financial_health.get(
            'score',
            0
        ) or 0
    )

    savings_rate = float(
        financial_health.get(
            'savings_rate',
            0
        ) or 0
    )

    budget_score = float(
        financial_health.get(
            'budget_score',
            0
        ) or 0
    )

    goal_score = float(
        financial_health.get(
            'goal_score',
            0
        ) or 0
    )

    spending_stability = float(
        financial_health.get(
            'spending_stability',
            0
        ) or 0
    )

    # ------------------------------------------------------
    # BEHAVIOURAL GROUP
    # ------------------------------------------------------

    cluster_name = (
        similar_user_insights.get(
            'cluster_name',
            'Unknown'
        )
    )

    # ------------------------------------------------------
    # NORMALIZE SAVINGS RATE
    # ------------------------------------------------------

    savings_component = max(
        0,
        min(
            savings_rate,
            100
        )
    )

    # ------------------------------------------------------
    # CALCULATE RISK SCORE
    #
    # Higher score = greater financial capacity/stability
    # for the prototype's risk-profile classification.
    # ------------------------------------------------------

    risk_score = (

        (health_score * 0.30) +

        (savings_component * 0.30) +

        (budget_score * 0.15) +

        (goal_score * 0.10) +

        (spending_stability * 0.15)

    )

    risk_score = round(
        max(
            0,
            min(
                risk_score,
                100
            )
        ),
        1
    )

    # ------------------------------------------------------
    # ADJUSTMENT BASED ON BEHAVIOURAL GROUP
    # ------------------------------------------------------

    if cluster_name == 'Financially Stressed':

        risk_score -= 15

    elif cluster_name == 'High Spending':

        risk_score -= 5

    elif cluster_name == 'High Saver':

        risk_score += 5

    risk_score = round(
        max(
            0,
            min(
                risk_score,
                100
            )
        ),
        1
    )

    # ------------------------------------------------------
    # PROFILE
    # ------------------------------------------------------

    if risk_score >= 70:

        profile = 'Growth'

        description = (
            'Your current financial behaviour shows '
            'relatively strong savings and financial '
            'stability.'
        )

        recommendation = (
            'You may have greater capacity to consider '
            'longer-term growth-oriented financial '
            'scenarios, while maintaining appropriate '
            'risk controls.'
        )

    elif risk_score >= 45:

        profile = 'Balanced'

        description = (
            'Your financial behaviour shows a balance '
            'between saving, spending and financial '
            'stability.'
        )

        recommendation = (
            'A balanced approach can be considered, '
            'with attention to diversification, goals '
            'and maintaining financial stability.'
        )

    else:

        profile = 'Conservative'

        description = (
            'Your current financial behaviour indicates '
            'that financial stability should receive '
            'greater priority.'
        )

        recommendation = (
            'Focus on strengthening savings, controlling '
            'spending and improving financial stability '
            'before considering higher-risk scenarios.'
        )

    # ------------------------------------------------------
    # RETURN PROFILE
    # ------------------------------------------------------

    return {

        'score': risk_score,

        'profile': profile,

        'description': description,

        'recommendation': recommendation,

        'cluster_name': cluster_name,

        'savings_rate': round(
            savings_rate,
            1
        ),

        'financial_health_score': round(
            health_score,
            1
        )

    }

# ==========================================================
# FINTERA AI - INVESTMENT SCENARIO ENGINE
# ==========================================================

def generate_investment_scenarios(
    monthly_amount,
    risk_profile
):

    try:
        monthly_amount = float(monthly_amount or 0)
    except (ValueError, TypeError):
        monthly_amount = 0

    monthly_amount = max(0, monthly_amount)

    # ------------------------------------------------------
    # SCENARIO ALLOCATIONS
    # ------------------------------------------------------

    scenarios = {

        'Conservative': {
            'Equity': 30,
            'Debt': 40,
            'Gold': 20,
            'Cash / Other': 10
        },

        'Balanced': {
            'Equity': 50,
            'Debt': 30,
            'Gold': 15,
            'Cash / Other': 5
        },

        'Growth': {
            'Equity': 70,
            'Debt': 15,
            'Gold': 10,
            'Cash / Other': 5
        }

    }

    scenario_data = {}

    for profile, allocation in scenarios.items():

        amounts = {}

        for asset, percentage in allocation.items():

            amounts[asset] = round(
                monthly_amount * percentage / 100,
                2
            )

        scenario_data[profile] = {

            'allocation': allocation,

            'amounts': amounts,

            'total': round(
                sum(amounts.values()),
                2
            )

        }

    # ------------------------------------------------------
    # DETERMINE RELEVANT SCENARIO
    # ------------------------------------------------------

    selected_profile = risk_profile.get(
        'profile',
        'Balanced'
    )

    if selected_profile not in scenario_data:
        selected_profile = 'Balanced'

    return {

        'monthly_amount': round(
            monthly_amount,
            2
        ),

        'selected_profile': selected_profile,

        'selected': scenario_data[selected_profile],

        'scenarios': scenario_data

    }

# ==========================================================
# FINTERA AI - FINANCIAL HEALTH ENGINE
# ==========================================================

def calculate_financial_health(transactions, funds, budgets=None, goals=None):

    # ------------------------------------------------------
    # SAFETY
    # ------------------------------------------------------

    if transactions is None:
        transactions = []

    if funds is None:
        funds = []

    if budgets is None:
        budgets = []

    if goals is None:
        goals = []


    # ------------------------------------------------------
    # CREATE DATAFRAME
    # ------------------------------------------------------

    transaction_df = pd.DataFrame(transactions)

    fund_df = pd.DataFrame(funds)


    # ------------------------------------------------------
    # DEFAULT VALUES
    # ------------------------------------------------------

    total_income = 0
    total_expenses = 0

    savings_rate = 0
    budget_score = 100
    goal_score = 0
    spending_stability = 100


    # ------------------------------------------------------
    # INCOME
    # ------------------------------------------------------

    if not fund_df.empty and 'amount' in fund_df.columns:

        fund_df['amount'] = pd.to_numeric(
            fund_df['amount'],
            errors='coerce'
        ).fillna(0)

        total_income = fund_df['amount'].sum()


    # ------------------------------------------------------
    # EXPENSES
    # ------------------------------------------------------

    if not transaction_df.empty and 'amount' in transaction_df.columns:

        transaction_df['amount'] = pd.to_numeric(
            transaction_df['amount'],
            errors='coerce'
        ).fillna(0)

        total_expenses = transaction_df['amount'].sum()


    # ------------------------------------------------------
    # SAVINGS RATE
    # ------------------------------------------------------

    if total_income > 0:

        savings = total_income - total_expenses

        savings_rate = (
            savings / total_income
        ) * 100

    else:

        savings_rate = 0


    # Keep within 0-100 for scoring

    savings_score = max(
        0,
        min(savings_rate, 100)
    )


    # ------------------------------------------------------
    # BUDGET SCORE
    # ------------------------------------------------------

    if budgets:

        budget_percentages = []

        for budget in budgets:

            try:

                budget_amount = float(
                    budget.get('Amount', 0) or 0
                )

                spent = float(
                    budget.get('Spent', 0) or 0
                )

                if budget_amount > 0:

                    usage = (
                        spent / budget_amount
                    ) * 100

                    budget_percentages.append(
                        usage
                    )

            except (ValueError, TypeError):

                continue


        if budget_percentages:

            average_usage = sum(
                budget_percentages
            ) / len(budget_percentages)

            budget_score = max(
                0,
                min(
                    100,
                    100 - average_usage
                )
            )


    # ------------------------------------------------------
    # GOAL SCORE
    # ------------------------------------------------------

    if goals:

        goal_percentages = []

        for goal in goals:

            try:

                target = float(
                    goal.get('TargetAmount', 0) or 0
                )

                saved = float(
                    goal.get('SavedAmount', 0) or 0
                )

                if target > 0:

                    progress = (
                        saved / target
                    ) * 100

                    goal_percentages.append(
                        min(progress, 100)
                    )

            except (ValueError, TypeError):

                continue


        if goal_percentages:

            goal_score = (
                sum(goal_percentages)
                / len(goal_percentages)
            )


    # ------------------------------------------------------
    # SPENDING STABILITY
    # ------------------------------------------------------

    if (
        not transaction_df.empty
        and 'amount' in transaction_df.columns
    ):

        if len(transaction_df) >= 2:

            mean_expense = (
                transaction_df['amount'].mean()
            )

            std_expense = (
                transaction_df['amount'].std()
            )

            if mean_expense > 0:

                coefficient_variation = (
                    std_expense /
                    mean_expense
                )

                spending_stability = max(
                    0,
                    min(
                        100,
                        100 -
                        (coefficient_variation * 50)
                    )
                )


    # ------------------------------------------------------
    # FINAL FINANCIAL HEALTH SCORE
    # ------------------------------------------------------

    financial_health_score = (

        (savings_score * 0.40) +

        (budget_score * 0.25) +

        (goal_score * 0.20) +

        (spending_stability * 0.15)

    )


    financial_health_score = round(
        max(
            0,
            min(
                100,
                financial_health_score
            )
        ),
        1
    )


    # ------------------------------------------------------
    # PROFILE
    # ------------------------------------------------------

    if financial_health_score >= 80:

        profile = "Excellent"

    elif financial_health_score >= 65:

        profile = "Healthy"

    elif financial_health_score >= 50:

        profile = "Balanced"

    elif financial_health_score >= 35:

        profile = "Needs Attention"

    else:

        profile = "High Risk"


    # ------------------------------------------------------
    # RETURN AI FEATURES
    # ------------------------------------------------------

    return {

        'score': financial_health_score,

        'profile': profile,

        'savings_rate': round(
            savings_rate,
            1
        ),

        'budget_score': round(
            budget_score,
            1
        ),

        'goal_score': round(
            goal_score,
            1
        ),

        'spending_stability': round(
            spending_stability,
            1
        ),

        'total_income': round(
            total_income,
            2
        ),

        'total_expenses': round(
            total_expenses,
            2
        )

    }

@login.user_loader
def load_user(user_id):
    if not db:
        return None
    try:
        doc = db.collection('users').document(user_id).get()
        if doc.exists:
            return User(user_id, doc.to_dict())
        return None
    except Exception as e:
        print(f"Error loading user {user_id}: {e}")
        return None
def admin_required(view_function):

    from functools import wraps

    @wraps(view_function)
    def wrapped_view(*args, **kwargs):

        if not session.get('admin_logged_in'):
            return redirect(url_for('admin_login'))

        return view_function(*args, **kwargs)

    return wrapped_view

def send_feedback_email(subject, body, user_email=None):
    if not sendermail or not senderpass or not receiver:
        print("Email environment variables are not set. Skipping email sending.")
        return

    msg = EmailMessage()
    msg['Subject'] = subject
    msg['From'] = sendermail
    msg['To'] = receiver
    msg.set_content(body, charset='utf-8')
    if user_email:
        msg['Reply-To'] = user_email
    try:
        with smtplib.SMTP('smtp.gmail.com', 587) as server:
            server.starttls()
            server.login(sendermail, senderpass)
            server.sendmail(msg['From'],[msg['To']],msg.as_string())
        print("Feedback email sent successfully.")
        
    except Exception as e:
        print(f"Failed to send email: {e}")


@app.route('/')
def new_htt():
    return render_template('index.html')

@app.route('/data')
@login_required
def data():
    if not db:
        return "Firestore is not connected.", 500

    user_id = current_user.get_id()

    transactions_ref = (
        db.collection('users')
        .document(user_id)
        .collection('transactions')
    )

    # Get filter values from URL
    search = request.args.get('search', '').strip()
    category_filter = request.args.get('category', '').strip()
    date_from = request.args.get('date_from', '').strip()
    date_to = request.args.get('date_to', '').strip()

    transactions = []

    for doc in transactions_ref.stream():
        data_item = doc.to_dict()

        transaction = {
            'id': doc.id,
            'amount': data_item.get('Amount', 0),
            'category': data_item.get('Category', 'Other'),
            'description': data_item.get('Desc', ''),
            'date': data_item.get('TransactionDate', '')
        }

        # Search filter
        if search:
            search_text = (
                f"{transaction['category']} "
                f"{transaction['description']} "
                f"{transaction['amount']}"
            ).lower()

            if search.lower() not in search_text:
                continue

        # Category filter
        if (
            category_filter
            and transaction['category'] != category_filter
        ):
            continue

        # Date from filter
        if date_from:
            if transaction['date'] < date_from:
                continue

        # Date to filter
        if date_to:
            if transaction['date'] > date_to:
                continue

        transactions.append(transaction)

    # Sort newest first
    transactions.sort(
        key=lambda x: x['date'],
        reverse=True
    )

    # Get unique categories for dropdown
    all_categories = set()

    for doc in transactions_ref.stream():
        data_item = doc.to_dict()
        category = data_item.get('Category')

        if category:
            all_categories.add(category)

    categories = sorted(all_categories)

    return render_template(
        'data.html',
        transactions=transactions,
        categories=categories,
        search=search,
        category_filter=category_filter,
        date_from=date_from,
        date_to=date_to
    )

@app.route('/export_data')
@login_required
def export_data():
    if not db:
        return "Firestore is not connected.", 500

    user_id = current_user.get_id()

    transactions_ref = (
        db.collection('users')
        .document(user_id)
        .collection('transactions')
    )

    # Get the same filters used on the Data page
    search = request.args.get('search', '').strip()
    category_filter = request.args.get('category', '').strip()
    date_from = request.args.get('date_from', '').strip()
    date_to = request.args.get('date_to', '').strip()

    filtered_data = []

    for doc in transactions_ref.stream():

        data_item = doc.to_dict()

        amount = data_item.get('Amount', 0)
        category = data_item.get('Category', 'Other')
        description = data_item.get('Desc', '')
        date = data_item.get('TransactionDate', '')

        # Search
        if search:

            search_text = (
                f"{category} "
                f"{description} "
                f"{amount}"
            ).lower()

            if search.lower() not in search_text:
                continue

        # Category
        if category_filter and category != category_filter:
            continue

        # From date
        if date_from and date < date_from:
            continue

        # To date
        if date_to and date > date_to:
            continue

        filtered_data.append({
            'Date': date,
            'Category': category,
            'Description': description,
            'Amount': amount
        })

    # Sort newest first
    filtered_data.sort(
        key=lambda x: x['Date'],
        reverse=True
    )

    # Create CSV
    import csv
    from io import StringIO

    output = StringIO()

    writer = csv.DictWriter(
        output,
        fieldnames=[
            'Date',
            'Category',
            'Description',
            'Amount'
        ]
    )

    writer.writeheader()

    for row in filtered_data:
        writer.writerow(row)

    response = make_response(output.getvalue())

    response.headers['Content-Disposition'] = (
        'attachment; filename=fintera_data.csv'
    )

    response.headers['Content-Type'] = (
        'text/csv; charset=utf-8'
    )

    return response


@app.route('/ui')
@login_required
def ui():

    if not db:
        return "Firestore is not connected.", 500

    user_id = current_user.get_id()

    try:

        # ==========================================================
        # FIRESTORE REFERENCES
        # ==========================================================

        user_ref = db.collection('users').document(user_id)

        transactions_ref = user_ref.collection('transactions')
        funds_ref = user_ref.collection('funds')
        budgets_ref = user_ref.collection('budgets')
        goals_ref = user_ref.collection('goals')


        # ==========================================================
        # FETCH EXPENSE TRANSACTIONS
        # ==========================================================

        transactions = []

        for doc in transactions_ref.stream():

            data = doc.to_dict()

            try:
                amount = float(
                    data.get('Amount', 0) or 0
                )
            except (ValueError, TypeError):
                amount = 0

            transaction = {
                'id': doc.id,
                'category': data.get(
                    'Category',
                    'Other'
                ),
                'amount': amount,
                'description': data.get(
                    'Desc',
                    'No description'
                ),
                'date': data.get(
                    'TransactionDate',
                    ''
                )
            }

            transactions.append(transaction)


        # ==========================================================
        # FETCH FUNDS / INCOME
        # ==========================================================

        funds = []

        for doc in funds_ref.stream():

            data = doc.to_dict()

            try:
                amount = float(
                    data.get('Amount', 0) or 0
                )
            except (ValueError, TypeError):
                amount = 0

            fund = {
                'id': doc.id,
                'category': data.get(
                    'Category',
                    'Other'
                ),
                'amount': amount,
                'description': data.get(
                    'Description',
                    data.get(
                        'Desc',
                        'No description'
                    )
                ),
                'date': data.get(
                    'TransacDate',
                    ''
                )
            }

            funds.append(fund)


        # ==========================================================
        # BASIC TOTALS
        # ==========================================================

        total_funds = sum(
            fund['amount']
            for fund in funds
        )

        total_spending = sum(
            transaction['amount']
            for transaction in transactions
        )

        savings = (
            total_funds -
            total_spending
        )


        # ==========================================================
        # SAVINGS PERCENTAGE
        # ==========================================================

        if total_funds > 0:

            savings_percentage = (
                savings /
                total_funds
            ) * 100

        else:

            savings_percentage = 0

        savings_percentage = round(
            savings_percentage,
            1
        )


        # ==========================================================
        # CURRENT MONTH SPENDING
        # ==========================================================

        today = datetime.now()

        current_month = today.month
        current_year = today.year

        monthly_spending = 0

        for transaction in transactions:

            date_string = transaction['date']

            try:

                transaction_date = datetime.strptime(
                    date_string,
                    '%Y-%m-%d'
                )

                if (
                    transaction_date.month ==
                    current_month
                    and
                    transaction_date.year ==
                    current_year
                ):

                    monthly_spending += (
                        transaction['amount']
                    )

            except (ValueError, TypeError):

                pass


        # ==========================================================
        # CATEGORY-WISE SPENDING
        # ==========================================================

        category_totals = {}

        for transaction in transactions:

            category = transaction['category']
            amount = transaction['amount']

            if category not in category_totals:

                category_totals[category] = 0

            category_totals[category] += amount


        sorted_categories = sorted(
            category_totals.items(),
            key=lambda item: item[1],
            reverse=True
        )

        category_labels = [
            category
            for category, amount
            in sorted_categories
        ]

        category_values = [
            round(amount, 2)
            for category, amount
            in sorted_categories
        ]


        # ==========================================================
        # DAILY EXPENSE DATA
        # ==========================================================

        daily_spending = {}

        for transaction in transactions:

            date_string = transaction['date']
            amount = transaction['amount']

            if date_string:

                if date_string not in daily_spending:

                    daily_spending[date_string] = 0

                daily_spending[date_string] += amount


        sorted_dates = sorted(
            daily_spending.keys()
        )

        expense_dates = sorted_dates

        expense_values = [
            round(
                daily_spending[date],
                2
            )
            for date in sorted_dates
        ]


        # ==========================================================
        # RECENT TRANSACTIONS
        # ==========================================================

        recent_transactions = sorted(
            transactions,
            key=lambda transaction:
                transaction['date'],
            reverse=True
        )[:5]


        # ==========================================================
        # FETCH BUDGETS
        # OPTIMIZED CATEGORY + MONTH CALCULATION
        # ==========================================================

        budgets = []

        category_month_spending = {}

        for transaction in transactions:

            category = transaction.get(
                'category',
                'Other'
            )

            transaction_date = transaction.get(
                'date',
                ''
            )

            amount = transaction.get(
                'amount',
                0
            )

            if not transaction_date:
                continue

            month = transaction_date[:7]

            key = (
                category,
                month
            )

            category_month_spending[key] = (
                category_month_spending.get(
                    key,
                    0
                )
                + amount
            )


        for budget_doc in budgets_ref.stream():

            data = budget_doc.to_dict()

            category = data.get(
                'Category',
                'Other'
            )

            month = data.get(
                'Month',
                ''
            )

            try:

                budget_amount = float(
                    data.get(
                        'Amount',
                        0
                    ) or 0
                )

            except (ValueError, TypeError):

                budget_amount = 0

            spent = category_month_spending.get(
                (
                    category,
                    month
                ),
                0
            )

            data['Spent'] = spent

            budgets.append(data)


        # ==========================================================
        # FETCH FINANCIAL GOALS
        # ==========================================================

        goals = []

        for doc in goals_ref.stream():

            data = doc.to_dict()

            goals.append(data)


        # ==========================================================
        # FINTERA AI - FINANCIAL HEALTH
        # ==========================================================

        financial_health = calculate_financial_health(

            transactions=transactions,

            funds=funds,

            budgets=budgets,

            goals=goals

        )


        # ==========================================================
        # SIMILAR USER BEHAVIOUR
        # ==========================================================

        similar_user_insights = (
            get_similar_user_insights(
                current_user.get_id()
            )
        )


        # ==========================================================
        # PERSONALIZED RECOMMENDATIONS
        # ==========================================================

        recommendations = (
            generate_financial_recommendations(

                financial_health=financial_health,

                similar_user_insights=(
                    similar_user_insights
                ),

                budgets=budgets,

                goals=goals,

                transactions=transactions,

                funds=funds

            )
        )


        # ==========================================================
        # FINANCIAL RISK PROFILE
        # ==========================================================

        risk_profile = calculate_risk_profile(

            financial_health=financial_health,

            similar_user_insights=(
                similar_user_insights
            )

        )


        # ==========================================================
        # USER INVESTMENT AMOUNT
        # ==========================================================

        investment_amount = request.args.get(
            'investment_amount',
            '10000'
        )

        try:

            investment_amount = float(
                investment_amount
            )

        except (ValueError, TypeError):

            investment_amount = 10000

        if investment_amount < 0:

            investment_amount = 0


        # ==========================================================
        # INVESTMENT SCENARIOS
        # ==========================================================

        investment_scenarios = (
            generate_investment_scenarios(

                monthly_amount=investment_amount,

                risk_profile=risk_profile

            )
        )


        # ==========================================================
        # SMART BUDGET ALERTS
        # ==========================================================

        budget_alerts = []

        current_month_string = (
            datetime.now().strftime('%Y-%m')
        )


        # IMPORTANT:
        # Use already fetched budgets.
        # DO NOT query Firestore again.

        for budget_data in budgets:

            if budget_data.get(
                'Month'
            ) != current_month_string:

                continue


            category = budget_data.get(
                'Category',
                'Other'
            )


            try:

                budget_amount = float(
                    budget_data.get(
                        'Amount',
                        0
                    ) or 0
                )

            except (ValueError, TypeError):

                budget_amount = 0


            if budget_amount <= 0:

                continue


            spent = budget_data.get(
                'Spent',
                0
            )


            percentage = (
                spent /
                budget_amount
            ) * 100


            # --------------------------------------------------
            # BUDGET EXCEEDED
            # --------------------------------------------------

            if percentage > 100:

                budget_alerts.append({

                    'type': 'danger',

                    'icon':
                        'bi-exclamation-triangle-fill',

                    'category':
                        category,

                    'message': (
                        f'You exceeded your '
                        f'{category} budget '
                        f'by ₹'
                        f'{spent - budget_amount:,.2f}.'
                    ),

                    'percentage':
                        round(
                            percentage,
                            1
                        )

                })


            # --------------------------------------------------
            # 80% OR MORE
            # --------------------------------------------------

            elif percentage >= 80:

                budget_alerts.append({

                    'type': 'warning',

                    'icon':
                        'bi-exclamation-circle-fill',

                    'category':
                        category,

                    'message': (
                        f'You have used '
                        f'{percentage:.1f}% '
                        f'of your '
                        f'{category} budget.'
                    ),

                    'percentage':
                        round(
                            percentage,
                            1
                        )

                })


            # --------------------------------------------------
            # WITHIN BUDGET
            # --------------------------------------------------

            else:

                budget_alerts.append({

                    'type': 'success',

                    'icon':
                        'bi-check-circle-fill',

                    'category':
                        category,

                    'message': (
                        f'Your '
                        f'{category} spending '
                        f'is within the budget.'
                    ),

                    'percentage':
                        round(
                            percentage,
                            1
                        )

                })


        # ==========================================================
        # USER NAME
        # ==========================================================

        username = current_user.get_id()


        # ==========================================================
        # RENDER DASHBOARD
        # ==========================================================

        return render_template(

            'ui.html',

            username=username,

            current_date=datetime.now(),

            total_funds=round(
                total_funds,
                2
            ),

            total_spending=round(
                total_spending,
                2
            ),

            savings=round(
                savings,
                2
            ),

            savings_percentage=
                savings_percentage,

            monthly_spending=round(
                monthly_spending,
                2
            ),

            category_labels=
                category_labels,

            category_values=
                category_values,

            expense_dates=
                expense_dates,

            expense_values=
                expense_values,

            recent_transactions=
                recent_transactions,

            budget_alerts=
                budget_alerts,


            # ======================================================
            # FINTERA AI
            # ======================================================

            financial_health_score=
                financial_health['score'],

            financial_profile=
                financial_health['profile'],

            financial_savings_rate=
                financial_health['savings_rate'],

            financial_budget_score=
                financial_health['budget_score'],

            financial_goal_score=
                financial_health['goal_score'],

            financial_spending_stability=
                financial_health[
                    'spending_stability'
                ],


            # ======================================================
            # SIMILAR USER AI
            # ======================================================

            similar_cluster_name=
                similar_user_insights[
                    'cluster_name'
                ],

            similar_users_count=
                similar_user_insights[
                    'similar_users'
                ],

            similar_average_income=
                similar_user_insights[
                    'average_income'
                ],

            similar_average_expenses=
                similar_user_insights[
                    'average_expenses'
                ],

            similar_average_savings=
                similar_user_insights[
                    'average_savings'
                ],

            similar_average_savings_rate=
                similar_user_insights[
                    'average_savings_rate'
                ],

            similar_average_transactions=
                similar_user_insights[
                    'average_transactions'
                ],

            similar_average_goals=
                similar_user_insights[
                    'average_goals'
                ],

            similar_user_insight=
                similar_user_insights[
                    'insight'
                ],
            # ======================================================
            # AI RECOMMENDATIONS
            # ======================================================

            recommendations=
                recommendations,


            # ======================================================
            # RISK PROFILE
            # ======================================================

            risk_profile=
                risk_profile,


            # ======================================================
            # INVESTMENT SCENARIOS
            # ======================================================

            investment_scenarios=
                investment_scenarios

        )


    except Exception as e:

        print(
            f"Dashboard error: "
            f"{type(e).__name__}: {e}"
        )

        return render_template(

            'ui.html',

            username=
                current_user.get_id(),

            total_funds=0,

            total_spending=0,

            savings=0,

            savings_percentage=0,

            monthly_spending=0,

            category_labels=[],

            category_values=[],

            expense_dates=[],

            expense_values=[],

            recent_transactions=[],

            budget_alerts=[],

            error=
                "Unable to load dashboard data."

        )

@app.route('/login', methods=['GET', 'POST'])
def log():
    if current_user.is_authenticated:
        return redirect(url_for('ui'))

    if request.method == 'POST':
        userid_from_form = request.form['user']
        passw_from_form = request.form['passw']

        if not userid_from_form or not passw_from_form:
            error_msg = "Both UserID and password are required"
            return render_template('login.html', error=error_msg)
        
        if not db:
            error_msg = "Database connection error."
            return render_template('login.html', error=error_msg)
    
        try:
            doc_ref = db.collection('users').document(userid_from_form)
            doc = doc_ref.get()

            if doc.exists:
                user_data = doc.to_dict()
                if check_password_hash(user_data.get('Password'), passw_from_form):
                    # Authentication successful
                    user_obj = User(doc.id, user_data)
                    login_user(user_obj)
                    return redirect(url_for('ui'))
                else:
                    error_msg = "Invalid UserID or password"
                    return render_template('login.html', error=error_msg)
            else:
                error_msg = "Invalid UserID or password"
                return render_template('login.html', error=error_msg)
        except Exception as e:
            print(f"Login error: {e}")
            error_msg = "An error occurred during login."
            return render_template('login.html', error=error_msg)

    return render_template('login.html')


@app.route('/admin/login', methods=['GET', 'POST'])
def admin_login():

    if session.get('admin_logged_in'):
        return redirect(url_for('admin_dashboard'))

    if request.method == 'POST':

        admin_id = request.form.get('admin_id', '').strip()
        password = request.form.get('password', '')

        # Configure admin credentials as environment variables on the hosting provider.
        ADMIN_ID = os.getenv("ADMIN_ID", "")
        ADMIN_PASSWORD_HASH = os.getenv("ADMIN_PASSWORD_HASH", "")

        if (ADMIN_ID and ADMIN_PASSWORD_HASH and admin_id == ADMIN_ID
                and check_password_hash(ADMIN_PASSWORD_HASH, password)):

            session['admin_logged_in'] = True
            session['admin_id'] = admin_id
            session['admin_role'] = 'admin'

            return redirect(url_for('admin_dashboard'))

        return render_template(
            'admin_login.html',
            error='Invalid Admin ID or password.'
        )

    return render_template('admin_login.html')

@app.route('/admin/logout')
def admin_logout():

    session.pop('admin_logged_in', None)
    session.pop('admin_id', None)
    session.pop('admin_role', None)

    return redirect(url_for('admin_login'))

@app.route('/admin/dashboard')
@admin_required
def admin_dashboard():

    if not db:
        return "Firestore is not connected.", 500

    try:

        users_ref = db.collection('users')
        user_docs = list(users_ref.stream())

        total_users = len(user_docs)

        total_income = 0
        total_expenses = 0
        total_transactions = 0
        total_goals = 0

        user_statistics = []

        for user_doc in user_docs:

            user_id = user_doc.id
            user_ref = users_ref.document(user_id)

            # -------------------------
            # Income
            # -------------------------

            funds_docs = user_ref.collection('funds').stream()

            user_income = 0

            for fund_doc in funds_docs:

                data = fund_doc.to_dict()

                try:
                    amount = float(
                        data.get('Amount', 0) or 0
                    )
                except (ValueError, TypeError):
                    amount = 0

                user_income += amount

            # -------------------------
            # Expenses
            # -------------------------

            transaction_docs = (
                user_ref
                .collection('transactions')
                .stream()
            )

            user_expenses = 0
            user_transaction_count = 0

            for transaction_doc in transaction_docs:

                data = transaction_doc.to_dict()

                try:
                    amount = float(
                        data.get('Amount', 0) or 0
                    )
                except (ValueError, TypeError):
                    amount = 0

                user_expenses += amount
                user_transaction_count += 1

            # -------------------------
            # Goals
            # -------------------------

            goal_docs = (
                user_ref
                .collection('goals')
                .stream()
            )

            user_goal_count = 0

            for goal_doc in goal_docs:
                user_goal_count += 1

            # -------------------------
            # User calculations
            # -------------------------

            user_savings = (
                user_income - user_expenses
            )

            if user_income > 0:

                user_savings_rate = (
                    user_savings / user_income
                ) * 100

            else:

                user_savings_rate = 0

            # -------------------------
            # Global totals
            # -------------------------

            total_income += user_income
            total_expenses += user_expenses
            total_transactions += user_transaction_count
            total_goals += user_goal_count

            user_statistics.append({

                'user_id': user_id,

                'income': round(
                    user_income, 2
                ),

                'expenses': round(
                    user_expenses, 2
                ),

                'savings': round(
                    user_savings, 2
                ),

                'savings_rate': round(
                    user_savings_rate, 1
                ),

                'transactions':
                    user_transaction_count,

                'goals':
                    user_goal_count

            })

        # -------------------------
        # Global savings
        # -------------------------

        total_savings = (
            total_income - total_expenses
        )

        if total_income > 0:

            average_savings_rate = (
                total_savings /
                total_income
            ) * 100

        else:

            average_savings_rate = 0

        # Train ML model

        user_statistics, ml_dataset, cluster_summary = (
            train_user_behavior_clusters(
            user_statistics
            )
        )

        # ==========================================
        # ML CLUSTER COUNTS
        # ==========================================

        cluster_counts = {
            'High Saver': 0,
            'Balanced': 0,
            'High Spending': 0,
            'Financially Stressed': 0
        }

        for user in user_statistics:

            cluster_name = user.get(
                'cluster_name'
            )

            if cluster_name in cluster_counts:
                cluster_counts[cluster_name] += 1
        user_labels = []
        income_data = []
        expense_data = []
        savings_data = []
        savings_rate_data = []
        transaction_data = []

        for user in user_statistics:

            user_labels.append(user['user_id'])

            income_data.append(user['income'])

            expense_data.append(user['expenses'])

            savings_data.append(user['savings'])

            savings_rate_data.append(user['savings_rate'])

            transaction_data.append(user['transactions'])

        return render_template(

            'admin_dashboard.html',

            admin_id=session.get(
                'admin_id'
            ),

            admin_role=session.get(
                'admin_role'
            ),

            total_users=total_users,

            total_income=round(
                total_income, 2
            ),

            total_expenses=round(
                total_expenses, 2
            ),

            total_savings=round(
                total_savings, 2
            ),
            cluster_counts=cluster_counts,

            average_savings_rate=round(
                average_savings_rate, 1
            ),
            user_labels=user_labels,
            income_data=income_data,
            expense_data=expense_data,
            savings_data=savings_data,
            savings_rate_data=savings_rate_data,
            transaction_data=transaction_data,

            total_transactions=
                total_transactions,

            total_goals=
                total_goals,

                        user_statistics=
                user_statistics,

            ml_dataset=ml_dataset.to_dict(
                orient='records'
            ) if ml_dataset is not None else [],

            cluster_summary=cluster_summary,

        )

    except Exception as e:

        print(
            f"Admin dashboard error: {e}"
        )

        return (
            "Error loading admin dashboard.",
            500
        )

@app.route('/logout')
@login_required 
def logout():
    logout_user()
    return redirect(url_for('log'))

@app.route('/mod', methods=['GET', 'POST'])
@login_required
def mod_page():
    if not db:
        return "Firestore is not connected.", 500
        
    user_id = current_user.get_id()
    transactions_ref = db.collection('users').document(user_id).collection('transactions')

    if request.method == 'POST':
        try:
            category_from_form = request.form['category']
            amt = int(request.form['amount'])
            desc = request.form['desc']
            date = request.form['date']
            transdate_iso = datetime.strptime(date, '%Y-%m-%d').date().isoformat()

            data_to_add = {
                'Category': category_from_form,
                'Amount': amt,
                'Desc': desc,
                'TransactionDate': transdate_iso, 
                'date_created': datetime.now(timezone.utc)
            }
            transactions_ref.add(data_to_add)
            
            return redirect(url_for('mod_page'))
        except Exception as e:
            print(f"Error adding transaction: {e}")
            flash("Error adding transaction. Check input values.", 'error')
            pass
    
    try:
        docs_stream = transactions_ref.order_by('TransactionDate').stream()
        
        all_transc = []
        category_totals = {}
        total_spending = 0

        for doc in docs_stream:
            data = doc.to_dict()
            data['sno2'] = doc.id  
            try:
                date_obj = datetime.fromisoformat(data['TransactionDate']).date()
                data['TransactionDateDisplay'] = date_obj.strftime('%Y-%m-%d') # Format for display
            except:
                data['TransactionDateDisplay'] = data.get('TransactionDate', 'N/A')

            all_transc.append(data)
            
            amount = int(data.get('Amount', 0))
            category = data.get('Category')
            
            total_spending += amount
            if category:
                category_totals[category] = category_totals.get(category, 0) + amount

        labels3 = list(category_totals.keys())
        values3 = list(category_totals.values())

        return render_template(
            'modify.html', 
            alltransc=all_transc, 
            labels3=labels3, 
            values3=values3, 
            totalspending=total_spending
        )

    except Exception as e:
        print(f"Error fetching transactions: {e}")
        return render_template('modify.html', alltransc=[], labels3=[], values3=[], totalspending=0, error="Could not load data.")

@app.route('/edit_transaction/<transaction_id>', methods=['GET', 'POST'])
@login_required
def edit_transaction(transaction_id):
    if not db:
        return "Firestore is not connected.", 500

    user_id = current_user.get_id()

    transaction_ref = (
        db.collection('users')
        .document(user_id)
        .collection('transactions')
        .document(transaction_id)
    )

    try:
        # Get the transaction
        transaction_doc = transaction_ref.get()

        if not transaction_doc.exists:
            flash("Transaction not found.", "error")
            return redirect(url_for('mod_page'))

        transaction = transaction_doc.to_dict()

        # Update transaction
        if request.method == 'POST':
            category = request.form['category']
            amount = int(request.form['amount'])
            description = request.form['desc']
            date = request.form['date']

            transaction_ref.update({
                'Category': category,
                'Amount': amount,
                'Desc': description,
                'TransactionDate': date
            })

            flash("Transaction updated successfully.", "success")
            return redirect(url_for('mod_page'))

        return render_template(
            'edit_transaction.html',
            transaction=transaction,
            transaction_id=transaction_id
        )

    except Exception as e:
        print(f"Error editing transaction: {e}")
        flash("Error updating transaction.", "error")
        return redirect(url_for('mod_page'))

    
@app.route('/delete_transaction/<transaction_id>', methods=['POST'])
@login_required
def delete_transaction(transaction_id):
    if not db:
        return "Firestore is not connected.", 500

    user_id = current_user.get_id()

    transaction_ref = (
        db.collection('users')
        .document(user_id)
        .collection('transactions')
        .document(transaction_id)
    )

    try:
        transaction_doc = transaction_ref.get()

        if not transaction_doc.exists:
            flash("Transaction not found.", "error")
            return redirect(url_for('mod_page'))

        transaction_ref.delete()

        flash("Transaction deleted successfully.", "success")

    except Exception as e:
        print(f"Error deleting transaction: {e}")
        flash("Error deleting transaction.", "error")

    return redirect(url_for('mod_page'))
@app.route('/register', methods=['GET', 'POST'])
def reg_page():
    if current_user.is_authenticated:
        return redirect(url_for('ui'))

    if request.method == 'POST':
        user = request.form['userNew']
        passw = request.form['passwNew']
        hashed_password = generate_password_hash(passw,method='pbkdf2:sha256')
        contact = request.form['cont']
        email = request.form['email']

        if not user or not passw or not contact or not email:
            error_msg = "All fields are required"
            return render_template('register.html', error=error_msg)
        
        if not db:
            error_msg = "Database connection error."
            return render_template('register.html', error=error_msg)

        try:
            doc_ref = db.collection('users').document(user)
            doc = doc_ref.get()

            if doc.exists:
                error_msg = "UserID already taken, please choose a new one."
                return render_template('register.html', error=error_msg)
            
            data_to_set = {
                'UserID': user,
                'Password': hashed_password, 
                'Contact': contact,
                'Email': email,
                'date_created': datetime.now(timezone.utc)
            }
            doc_ref.set(data_to_set)
            
            return redirect(url_for('log'))
        
        except Exception as e:
            print(f"Registration error: {e}")
            error_msg = "An error occurred during registration."
            return render_template('register.html', error=error_msg)

    return render_template('register.html')

@app.route('/analysis')
@login_required
def ana():
    if not db:
        return "Firestore is not connected.", 500
        
    user_id = current_user.get_id()
    
    # --- Transactions Analysis (Spending) ---
    transactions_ref = db.collection('users').document(user_id).collection('transactions')
    # Order by date to ensure proper timeline for charts
    trans_docs = transactions_ref.order_by('TransactionDate').stream() 
    
    trans_by_date = {}
    for doc in trans_docs:
        data = doc.to_dict()
        date_str = data.get('TransactionDate')
        amount = int(data.get('Amount', 0))
        if date_str:
            trans_by_date[date_str] = trans_by_date.get(date_str, 0) + amount
            
    labels = list(trans_by_date.keys())
    values = list(trans_by_date.values())
    
    # --- Funds Analysis (Income/Savings) ---
    funds_ref = db.collection('users').document(user_id).collection('funds')
    # Order by date to ensure proper timeline for charts
    funds_docs = funds_ref.order_by('TransacDate').stream()
    
    funds_by_date = {}
    for doc in funds_docs:
        data = doc.to_dict()
        date_str = data.get('TransacDate')
        amount = int(data.get('Amount', 0))
        if date_str:
            funds_by_date[date_str] = funds_by_date.get(date_str, 0) + amount

    labels2 = list(funds_by_date.keys())
    values2 = list(funds_by_date.values())

    return render_template( 'analysis.html',labels2=labels2,values2=values2,labels1=labels,values1=values)

@app.route('/addfunds', methods=['GET', 'POST'])
@login_required
def add():
    if not db:
        return "Firestore is not connected.", 500
    user_id = current_user.get_id()
    funds_ref = db.collection('users').document(user_id).collection('funds')
    if request.method == 'POST':
        try:
            Categ = request.form['cat']  
            amount = int(request.form['amt'])
            Desc = request.form['desc']
            date = request.form['date']
            Transc_iso = datetime.strptime(date, '%Y-%m-%d').date().isoformat()
            data_to_add = {'Category': Categ, 'Amount': amount, 'Description': Desc, 'TransacDate': Transc_iso, # Store as ISO format string
                'date_created': datetime.now(timezone.utc) }
            funds_ref.add(data_to_add)
            return redirect(url_for('add'))
        except Exception as e:
            print(f"Error adding funds: {e}")
            flash("Error adding funds. Check input values.", 'error')
            pass

    money = 0
    try:
        for doc in funds_ref.stream():
            fund_data = doc.to_dict()
            money += float(fund_data.get('Amount', 0) or 0)
    except Exception as e:
        print(f"Error calculating total funds: {e}")
        money = 0
    docs_stream = funds_ref.stream()
    allfunds = []
    for doc in docs_stream:
        data = doc.to_dict()
        data['sno3'] = doc.id
        allfunds.append(data)

    return render_template('funds.html', allfunds=allfunds, allmoney=money)

@app.route('/summary')
@login_required
def summ():
    if not db:
        return "Firestore is not connected.", 500

    user_id = current_user.get_id()

    try:
        # -----------------------------
        # Calculate total funds
        # -----------------------------
        funds_ref = (
            db.collection('users')
            .document(user_id)
            .collection('funds')
        )

        money = 0

        for doc in funds_ref.stream():
            data = doc.to_dict()
            money += int(data.get('Amount', 0))

        # -----------------------------
        # Calculate total spending
        # -----------------------------
        trans_ref = (
            db.collection('users')
            .document(user_id)
            .collection('transactions')
        )

        spending = 0

        for doc in trans_ref.stream():
            data = doc.to_dict()
            spending += int(data.get('Amount', 0))

        # -----------------------------
        # Calculate savings
        # -----------------------------
        Total_Savings = money - spending

        return render_template(
            'summary.html',
            totalspending=spending,
            allmoney=money,
            savings=Total_Savings
        )

    except Exception as e:
        print(f"Error generating summary: {e}")

        return render_template(
            'summary.html',
            totalspending=0,
            allmoney=0,
            savings=0,
            error="Could not load data."
        )


@app.route('/budget', methods=['GET', 'POST'])
@login_required
def budget():
    if not db:
        return "Firestore is not connected.", 500

    user_id = current_user.get_id()
    user_ref = db.collection('users').document(user_id)

    budgets_ref = user_ref.collection('budgets')
    transactions_ref = user_ref.collection('transactions')

    # YYYY-MM, e.g. 2026-10
    selected_month = request.args.get(
        'month',
        datetime.now().strftime('%Y-%m')
    )

    try:
        # --------------------------------------------------
        # ADD / UPDATE BUDGET
        # --------------------------------------------------
        if request.method == 'POST':
            selected_month = request.form.get(
                'month',
                datetime.now().strftime('%Y-%m')
            )

            category = request.form.get('category', '').strip()
            amount_text = request.form.get('amount', '').strip()

            if not category or not amount_text:
                flash("Please enter a category and budget amount.", "error")
                return redirect(
                    url_for('budget', month=selected_month)
                )

            try:
                amount = float(amount_text)
            except ValueError:
                flash("Budget amount must be a valid number.", "error")
                return redirect(
                    url_for('budget', month=selected_month)
                )

            if amount <= 0:
                flash("Budget amount must be greater than zero.", "error")
                return redirect(
                    url_for('budget', month=selected_month)
                )

            # One budget per category per month.
            # Example document ID:
            # 2026-10_Food
            safe_category = category.replace('/', '_')

            budget_id = f"{selected_month}_{safe_category}"

            budgets_ref.document(budget_id).set({
                'Month': selected_month,
                'Category': category,
                'Amount': amount
            })

            flash(
                f"{category} budget saved successfully.",
                "success"
            )

            return redirect(
                url_for('budget', month=selected_month)
            )

        # --------------------------------------------------
        # GET BUDGETS FOR SELECTED MONTH
        # --------------------------------------------------

        budgets = []

        for doc in budgets_ref.stream():
            data = doc.to_dict()

            if data.get('Month') != selected_month:
                continue

            try:
                budget_amount = float(
                    data.get('Amount', 0) or 0
                )
            except (ValueError, TypeError):
                budget_amount = 0

            budgets.append({
                'id': doc.id,
                'category': data.get('Category', 'Other'),
                'amount': budget_amount
            })

        # --------------------------------------------------
        # CALCULATE ACTUAL SPENDING FOR SELECTED MONTH
        # --------------------------------------------------

        category_spending = {}

        for doc in transactions_ref.stream():
            data = doc.to_dict()

            date_string = data.get('TransactionDate', '')
            category = data.get('Category', 'Other')

            try:
                amount = float(data.get('Amount', 0) or 0)
            except (ValueError, TypeError):
                amount = 0

            # TransactionDate is YYYY-MM-DD.
            # First 7 characters therefore give YYYY-MM.
            if (
                isinstance(date_string, str)
                and date_string[:7] == selected_month
            ):
                category_spending[category] = (
                    category_spending.get(category, 0)
                    + amount
                )

        # --------------------------------------------------
        # BUILD BUDGET PROGRESS DATA
        # --------------------------------------------------

        budget_data = []

        total_budget = 0
        total_spent = 0

        for item in budgets:
            category = item['category']
            budget_amount = item['amount']

            spent = category_spending.get(category, 0)

            remaining = budget_amount - spent

            if budget_amount > 0:
                percentage = (spent / budget_amount) * 100
            else:
                percentage = 0

            budget_data.append({
                'id': item['id'],
                'category': category,
                'budget': round(budget_amount, 2),
                'spent': round(spent, 2),
                'remaining': round(remaining, 2),
                'percentage': round(percentage, 1),
                'over_budget': spent > budget_amount
            })

            total_budget += budget_amount
            total_spent += spent

        total_remaining = total_budget - total_spent

        if total_budget > 0:
            overall_percentage = (
                total_spent / total_budget
            ) * 100
        else:
            overall_percentage = 0

        return render_template(
            'budget.html',

            selected_month=selected_month,

            budgets=budget_data,

            total_budget=round(total_budget, 2),
            total_spent=round(total_spent, 2),
            total_remaining=round(total_remaining, 2),

            overall_percentage=round(
                overall_percentage,
                1
            )
        )

    except Exception as e:
        print(
            f"Budget error: {type(e).__name__}: {e}"
        )

        return render_template(
            'budget.html',

            selected_month=selected_month,

            budgets=[],

            total_budget=0,
            total_spent=0,
            total_remaining=0,
            overall_percentage=0,

            error="Unable to load budget information."
        )

@app.route('/delete_budget/<budget_id>', methods=['POST'])
@login_required
def delete_budget(budget_id):
    if not db:
        return "Firestore is not connected.", 500

    user_id = current_user.get_id()

    selected_month = request.form.get(
        'month',
        datetime.now().strftime('%Y-%m')
    )

    try:
        budget_ref = (
            db.collection('users')
            .document(user_id)
            .collection('budgets')
            .document(budget_id)
        )

        budget_doc = budget_ref.get()

        if not budget_doc.exists:
            flash("Budget not found.", "error")
        else:
            budget_ref.delete()
            flash(
                "Budget deleted successfully.",
                "success"
            )

    except Exception as e:
        print(
            f"Delete budget error: "
            f"{type(e).__name__}: {e}"
        )

        flash(
            "Unable to delete budget.",
            "error"
        )

    return redirect(
        url_for('budget', month=selected_month)
    )

@app.route('/goals', methods=['GET', 'POST'])
@login_required
def goals():
    if not db:
        return "Firestore is not connected.", 500

    user_id = current_user.get_id()

    user_ref = db.collection('users').document(user_id)
    goals_ref = user_ref.collection('goals')

    try:

        # ==================================================
        # CREATE / UPDATE GOAL
        # ==================================================

        if request.method == 'POST':

            goal_id = request.form.get('goal_id', '').strip()
            name = request.form.get('name', '').strip()
            target_amount_text = request.form.get(
                'target_amount',
                ''
            ).strip()

            saved_amount_text = request.form.get(
                'saved_amount',
                '0'
            ).strip()

            target_date = request.form.get(
                'target_date',
                ''
            ).strip()

            if not name or not target_amount_text:
                flash(
                    "Please enter a goal name and target amount.",
                    "error"
                )

                return redirect(url_for('goals'))

            try:
                target_amount = float(target_amount_text)
                saved_amount = float(saved_amount_text or 0)

            except ValueError:

                flash(
                    "Amounts must be valid numbers.",
                    "error"
                )

                return redirect(url_for('goals'))

            if target_amount <= 0:

                flash(
                    "Target amount must be greater than zero.",
                    "error"
                )

                return redirect(url_for('goals'))

            if saved_amount < 0:

                flash(
                    "Saved amount cannot be negative.",
                    "error"
                )

                return redirect(url_for('goals'))

            if saved_amount > target_amount:

                flash(
                    "Saved amount cannot exceed the target amount.",
                    "error"
                )

                return redirect(url_for('goals'))

            goal_data = {
                'Name': name,
                'TargetAmount': target_amount,
                'SavedAmount': saved_amount,
                'TargetDate': target_date
            }

            # ------------------------------------------------
            # UPDATE EXISTING GOAL
            # ------------------------------------------------

            if goal_id:

                goal_ref = goals_ref.document(goal_id)

                if goal_ref.get().exists:

                    goal_ref.update(goal_data)

                    flash(
                        "Financial goal updated successfully.",
                        "success"
                    )

                else:

                    flash(
                        "Goal not found.",
                        "error"
                    )

            # ------------------------------------------------
            # CREATE NEW GOAL
            # ------------------------------------------------

            else:

                goals_ref.add(goal_data)

                flash(
                    "Financial goal created successfully.",
                    "success"
                )

            return redirect(url_for('goals'))

        # ==================================================
        # LOAD GOALS
        # ==================================================

        goals_list = []

        for doc in goals_ref.stream():

            data = doc.to_dict()

            try:
                target_amount = float(
                    data.get('TargetAmount', 0) or 0
                )

            except (ValueError, TypeError):

                target_amount = 0

            try:
                saved_amount = float(
                    data.get('SavedAmount', 0) or 0
                )

            except (ValueError, TypeError):

                saved_amount = 0

            if target_amount > 0:

                percentage = (
                    saved_amount / target_amount
                ) * 100

            else:

                percentage = 0

            percentage = min(percentage, 100)

            remaining = target_amount - saved_amount

            goals_list.append({

                'id': doc.id,

                'name': data.get(
                    'Name',
                    'Unnamed Goal'
                ),

                'target': round(
                    target_amount,
                    2
                ),

                'saved': round(
                    saved_amount,
                    2
                ),

                'remaining': round(
                    remaining,
                    2
                ),

                'percentage': round(
                    percentage,
                    1
                ),

                'target_date': data.get(
                    'TargetDate',
                    ''
                ),

                'completed': saved_amount >= target_amount

            })

        # Newest goals first
        goals_list.reverse()

        return render_template(
            'goals.html',
            goals=goals_list
        )

    except Exception as e:

        print(
            f"Goals error: {type(e).__name__}: {e}"
        )

        return render_template(
            'goals.html',
            goals=[],
            error="Unable to load financial goals."
        )

@app.route('/delete_goal/<goal_id>', methods=['POST'])
@login_required
def delete_goal(goal_id):

    if not db:
        return "Firestore is not connected.", 500

    user_id = current_user.get_id()

    try:

        goal_ref = (
            db.collection('users')
            .document(user_id)
            .collection('goals')
            .document(goal_id)
        )

        goal_doc = goal_ref.get()

        if not goal_doc.exists:

            flash(
                "Goal not found.",
                "error"
            )

        else:

            goal_ref.delete()

            flash(
                "Financial goal deleted successfully.",
                "success"
            )

    except Exception as e:

        print(
            f"Delete goal error: "
            f"{type(e).__name__}: {e}"
        )

        flash(
            "Unable to delete goal.",
            "error"
        )

    return redirect(url_for('goals'))

@app.route('/edit_goal/<goal_id>', methods=['GET', 'POST'])
@login_required
def edit_goal(goal_id):

    if not db:
        return "Firestore is not connected.", 500

    user_id = current_user.get_id()

    goal_ref = (
        db.collection('users')
        .document(user_id)
        .collection('goals')
        .document(goal_id)
    )

    try:

        # ==================================================
        # GET EXISTING GOAL
        # ==================================================

        goal_doc = goal_ref.get()

        if not goal_doc.exists:

            flash(
                "Goal not found.",
                "error"
            )

            return redirect(url_for('goals'))

        goal = goal_doc.to_dict()

        # ==================================================
        # UPDATE GOAL
        # ==================================================

        if request.method == 'POST':

            name = request.form.get(
                'name',
                ''
            ).strip()

            target_amount_text = request.form.get(
                'target_amount',
                ''
            ).strip()

            saved_amount_text = request.form.get(
                'saved_amount',
                '0'
            ).strip()

            target_date = request.form.get(
                'target_date',
                ''
            ).strip()

            if not name or not target_amount_text:

                flash(
                    "Please enter a goal name and target amount.",
                    "error"
                )

                return redirect(
                    url_for(
                        'edit_goal',
                        goal_id=goal_id
                    )
                )

            try:

                target_amount = float(
                    target_amount_text
                )

                saved_amount = float(
                    saved_amount_text or 0
                )

            except ValueError:

                flash(
                    "Amounts must be valid numbers.",
                    "error"
                )

                return redirect(
                    url_for(
                        'edit_goal',
                        goal_id=goal_id
                    )
                )

            if target_amount <= 0:

                flash(
                    "Target amount must be greater than zero.",
                    "error"
                )

                return redirect(
                    url_for(
                        'edit_goal',
                        goal_id=goal_id
                    )
                )

            if saved_amount < 0:

                flash(
                    "Saved amount cannot be negative.",
                    "error"
                )

                return redirect(
                    url_for(
                        'edit_goal',
                        goal_id=goal_id
                    )
                )

            if saved_amount > target_amount:

                flash(
                    "Saved amount cannot exceed the target amount.",
                    "error"
                )

                return redirect(
                    url_for(
                        'edit_goal',
                        goal_id=goal_id
                    )
                )

            # ------------------------------------------------
            # UPDATE FIRESTORE
            # ------------------------------------------------

            goal_ref.update({

                'Name': name,

                'TargetAmount': target_amount,

                'SavedAmount': saved_amount,

                'TargetDate': target_date

            })

            flash(
                "Financial goal updated successfully.",
                "success"
            )

            return redirect(url_for('goals'))

        # ==================================================
        # DISPLAY EDIT FORM
        # ==================================================

        return render_template(
            'edit_goal.html',

            goal_id=goal_id,

            name=goal.get(
                'Name',
                ''
            ),

            target_amount=goal.get(
                'TargetAmount',
                0
            ),

            saved_amount=goal.get(
                'SavedAmount',
                0
            ),

            target_date=goal.get(
                'TargetDate',
                ''
            )
        )

    except Exception as e:

        print(
            f"Edit goal error: "
            f"{type(e).__name__}: {e}"
        )

        flash(
            "Unable to edit goal.",
            "error"
        )

        return redirect(url_for('goals'))

@app.route('/reports')
@login_required
def reports():
    if not db:
        return "Firestore is not connected.", 500

    user_id = current_user.get_id()

    user_ref = db.collection('users').document(user_id)

    transactions_ref = user_ref.collection('transactions')
    funds_ref = user_ref.collection('funds')
    budgets_ref = user_ref.collection('budgets')
    goals_ref = user_ref.collection('goals')

    # ==========================================================
    # SELECTED MONTH
    # ==========================================================

    selected_month = request.args.get(
        'month',
        datetime.now().strftime('%Y-%m')
    )

    try:

        # ======================================================
        # INCOME / FUNDS
        # ======================================================

        total_income = 0

        for doc in funds_ref.stream():

            data = doc.to_dict()

            date_string = data.get(
                'TransacDate',
                ''
            )

            if (
                isinstance(date_string, str)
                and date_string[:7] == selected_month
            ):

                try:
                    amount = float(
                        data.get('Amount', 0) or 0
                    )
                except (ValueError, TypeError):
                    amount = 0

                total_income += amount


        # ======================================================
        # EXPENSES
        # ======================================================

        total_expenses = 0

        category_spending = {}

        monthly_transactions = []

        for doc in transactions_ref.stream():

            data = doc.to_dict()

            date_string = data.get(
                'TransactionDate',
                ''
            )

            if not (
                isinstance(date_string, str)
                and date_string[:7] == selected_month
            ):
                continue

            try:
                amount = float(
                    data.get('Amount', 0) or 0
                )
            except (ValueError, TypeError):
                amount = 0

            category = data.get(
                'Category',
                'Other'
            )

            description = data.get(
                'Desc',
                'No description'
            )

            total_expenses += amount

            category_spending[category] = (
                category_spending.get(category, 0)
                + amount
            )

            monthly_transactions.append({

                'category': category,

                'description': description,

                'amount': round(
                    amount,
                    2
                ),

                'date': date_string

            })


        # ======================================================
        # NET SAVINGS
        # ======================================================

        net_savings = (
            total_income - total_expenses
        )


        # ======================================================
        # SAVINGS RATE
        # ======================================================

        if total_income > 0:

            savings_rate = (
                net_savings / total_income
            ) * 100

        else:

            savings_rate = 0


        # ======================================================
        # CATEGORY BREAKDOWN
        # ======================================================

        sorted_categories = sorted(
            category_spending.items(),
            key=lambda item: item[1],
            reverse=True
        )

        category_data = []

        for category, amount in sorted_categories:

            percentage = (
                amount / total_expenses * 100
                if total_expenses > 0
                else 0
            )

            category_data.append({

                'category': category,

                'amount': round(
                    amount,
                    2
                ),

                'percentage': round(
                    percentage,
                    1
                )

            })


        # ======================================================
        # BUDGET PERFORMANCE
        # ======================================================

        budget_data = []

        total_budget = 0

        for doc in budgets_ref.stream():

            data = doc.to_dict()

            if data.get('Month') != selected_month:
                continue

            category = data.get(
                'Category',
                'Other'
            )

            try:
                budget_amount = float(
                    data.get('Amount', 0) or 0
                )
            except (ValueError, TypeError):
                budget_amount = 0

            spent = category_spending.get(
                category,
                0
            )

            percentage = (
                spent / budget_amount * 100
                if budget_amount > 0
                else 0
            )

            budget_data.append({

                'category': category,

                'budget': round(
                    budget_amount,
                    2
                ),

                'spent': round(
                    spent,
                    2
                ),

                'remaining': round(
                    budget_amount - spent,
                    2
                ),

                'percentage': round(
                    percentage,
                    1
                ),

                'over_budget':
                    spent > budget_amount

            })

            total_budget += budget_amount


        # ======================================================
        # SORT TRANSACTIONS
        # ======================================================

        monthly_transactions.sort(
            key=lambda item: item['date'],
            reverse=True
        )


        # ======================================================
        # SMART FINANCIAL INSIGHTS
        # ======================================================

        insights = []

        # Highest spending category

        if category_data:

            highest_category = category_data[0]

            insights.append(
                f"Your highest spending category "
                f"was {highest_category['category']} "
                f"at ₹{highest_category['amount']:,.2f}."
            )


        # Savings insight

        if total_income > 0:

            if savings_rate >= 50:

                insights.append(
                    f"You saved {savings_rate:.1f}% "
                    f"of your recorded income this month."
                )

            elif savings_rate >= 20:

                insights.append(
                    f"Your savings rate was "
                    f"{savings_rate:.1f}% this month."
                )

            elif savings_rate >= 0:

                insights.append(
                    "Your expenses remained below "
                    "your recorded income this month."
                )

            else:

                insights.append(
                    "Your expenses exceeded your "
                    "recorded income this month."
                )


        # Budget insight

        exceeded_budgets = [
            item for item in budget_data
            if item['over_budget']
        ]

        if exceeded_budgets:

            names = ", ".join(
                item['category']
                for item in exceeded_budgets
            )

            insights.append(
                f"You exceeded your budget in: "
                f"{names}."
            )

        elif budget_data:

            insights.append(
                "You stayed within all of your "
                "category budgets."
            )


        # ======================================================
        # FINANCIAL GOALS
        # ======================================================

        goals_data = []

        for doc in goals_ref.stream():

            data = doc.to_dict()

            try:
                target = float(
                    data.get(
                        'TargetAmount',
                        0
                    ) or 0
                )
            except (ValueError, TypeError):
                target = 0

            try:
                saved = float(
                    data.get(
                        'SavedAmount',
                        0
                    ) or 0
                )
            except (ValueError, TypeError):
                saved = 0

            if target > 0:

                progress = (
                    saved / target
                ) * 100

            else:

                progress = 0

            goals_data.append({

                'name': data.get(
                    'Name',
                    'Unnamed Goal'
                ),

                'target': round(
                    target,
                    2
                ),

                'saved': round(
                    saved,
                    2
                ),

                'progress': round(
                    min(progress, 100),
                    1
                ),

                'completed':
                    saved >= target

            })


        # ======================================================
        # CHART DATA
        # ======================================================

        chart_labels = [
            item['category']
            for item in category_data
        ]

        chart_values = [
            item['amount']
            for item in category_data
        ]


        # ======================================================
        # RENDER REPORT
        # ======================================================

        return render_template(

            'reports.html',

            selected_month=selected_month,

            total_income=round(
                total_income,
                2
            ),

            total_expenses=round(
                total_expenses,
                2
            ),

            net_savings=round(
                net_savings,
                2
            ),

            savings_rate=round(
                savings_rate,
                1
            ),

            total_budget=round(
                total_budget,
                2
            ),

            category_data=category_data,

            budget_data=budget_data,

            monthly_transactions=monthly_transactions,

            insights=insights,

            goals_data=goals_data,

            chart_labels=chart_labels,

            chart_values=chart_values

        )

    except Exception as e:

        print(
            f"Monthly report error: "
            f"{type(e).__name__}: {e}"
        )

        return render_template(

            'reports.html',

            selected_month=selected_month,

            total_income=0,

            total_expenses=0,

            net_savings=0,

            savings_rate=0,

            total_budget=0,

            category_data=[],

            budget_data=[],

            monthly_transactions=[],

            insights=[],

            goals_data=[],

            chart_labels=[],

            chart_values=[],

            error="Unable to generate monthly report."

        )


@app.route('/feedback', methods = ['GET', 'POST'])
@login_required
def feed():
    if not db:
        flash("Database connection error. Feedback cannot be submitted.", 'error')
        # Redirecting to a safe page if db is down
        return redirect(url_for('log')) 
        
    is_logged_in = current_user.is_authenticated
    
    user_id = current_user.get_id() if is_logged_in else 'Anonymous'
    user_email_for_template = current_user.email if is_logged_in else ''
    
    if request.method == 'POST':
        feedback = request.form.get('feedback_msg')
        
        if is_logged_in:
            user_email_for_db = current_user.email
        else:
            # Note: This route is @login_required, so this 'else' block for anonymous 
            # submission will never be hit unless you remove the decorator.
            user_email_for_db = request.form.get('email_anon') 
            
        
        if not feedback:
            flash("Feedback message cannot be empty.", 'error')
            return render_template('feedback.html', 
                                   is_logged_in=is_logged_in, user_email=user_email_for_template)
            
        try:
            email_display = user_email_for_db if user_email_for_db else 'N/A'
            
            feedback_data = {
                'UserID': user_id,
                'Email': email_display,
                'Message': feedback,
                'is_logged_in': is_logged_in,
                'date_submitted': datetime.now(timezone.utc)
            }
            db.collection('feedback').add(feedback_data)
            flash("Thank you for your feedback!", 'success')
            
            email_identifier = user_email_for_db if user_email_for_db else user_id
            subject = f"New Feedback ({'Logged-in' if is_logged_in else 'Anonymous'}) from {email_identifier}"
            
            body = (
                f"User ID: {user_id}\n"
                f"Email: {email_display}\n"
                f"Feedback:\n---\n{feedback}\n---\n"
                f"Submitted on: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}"
            )
            
            send_feedback_email(subject, body, user_email_for_db)
            
            return redirect(url_for('feed')) 
        
        except Exception as e:
            print(f"Error processing feedback: {e}")
            flash("An error occurred while submitting feedback.", 'error')
            return render_template('feedback.html', 
                                   is_logged_in=is_logged_in, user_email=user_email_for_template)

    return render_template('feedback.html', is_logged_in = is_logged_in, user_email=user_email_for_template)



@app.route('/investments', methods=['GET', 'POST'])
@login_required
def investments():

    if not db:
        return "Firestore is not connected.", 500

    user_id = current_user.get_id()

    investments_ref = (
        db.collection('users')
        .document(user_id)
        .collection('investments')
    )

    if request.method == 'POST':

        try:
            name = request.form.get('name', '').strip()
            asset_type = request.form.get('asset_type', '').strip()
            amount = float(request.form.get('amount', 0))
            scheme_code = request.form.get('scheme_code', '').strip()
            current_value_raw = request.form.get('current_value', '').strip()

            if asset_type == 'Mutual Fund':
                current_value = 0
            else:
                if not current_value_raw:
                    raise ValueError("Current value is required for non-mutual-fund assets.")

                current_value = float(current_value_raw)
            purchase_date = request.form.get('purchase_date', '')
            notes = request.form.get('notes', '').strip()

            # -----------------------------
            # Basic validation
            # -----------------------------

            if not name:
                flash("Investment name is required.", "error")
                return redirect(url_for('investments'))

            if not asset_type:
                flash("Asset type is required.", "error")
                return redirect(url_for('investments'))

            if amount <= 0:
                flash("Investment amount must be greater than 0.", "error")
                return redirect(url_for('investments'))

            if current_value < 0:
                flash("Current value cannot be negative.", "error")
                return redirect(url_for('investments'))

            if not purchase_date:
                flash("Purchase date is required.", "error")
                return redirect(url_for('investments'))

            # -----------------------------
            # Calculate purchase NAV
            # -----------------------------

            purchase_nav = None
            units = None
            purchase_nav_date = None

            if asset_type == 'Mutual Fund' and scheme_code:
                nav_data = get_mutual_fund_nav_on_or_before_date(
                    scheme_code,
                    purchase_date
                )

                if nav_data:
                    purchase_nav = nav_data['nav']
                    purchase_nav_date = nav_data['date']
                    units = amount / purchase_nav


            # -----------------------------
            # Save investment
            # -----------------------------

            investment_data = {
                'Name': name,
                'AssetType': asset_type,
                'Amount': amount,
                'CurrentValue': current_value,
                'PurchaseDate': purchase_date,
                'Notes': notes,
                'SchemeCode': scheme_code,
                'PurchaseNAV': purchase_nav,
                'Units': units,
                'PurchaseNAVDate': purchase_nav_date,
                'CreatedAt': datetime.now(timezone.utc)
            }

            investments_ref.add(investment_data)

            flash("Investment added successfully.", "success")

            return redirect(url_for('investments'))

        except (ValueError, TypeError):

            flash(
                "Please enter valid numerical values for amount and current value.",
                "error"
            )

            return redirect(url_for('investments'))

        except Exception as e:

            print(
                f"Error adding investment: "
                f"{type(e).__name__}: {e}"
            )

            flash(
                "Unable to add investment.",
                "error"
            )

            return redirect(url_for('investments'))

    # ==========================================================
    # FETCH INVESTMENTS
    # ==========================================================

    investments_list = []

    total_invested = 0
    total_current_value = 0

    try:

        investment_docs = investments_ref.stream()
        for doc in investment_docs:

            data = doc.to_dict()

            data['id'] = doc.id

            amount = float(
                data.get('Amount', 0) or 0
            )

            # --------------------------------------------------
            # AUTOMATIC MUTUAL FUND VALUATION
            # --------------------------------------------------

            asset_type = data.get('AssetType', '')
            scheme_code = data.get('SchemeCode')
            units = data.get('Units')

            current_value = float(
                data.get('CurrentValue', 0) or 0
            )

            latest_nav = None
            latest_nav_date = None

            if (
                asset_type == 'Mutual Fund'
                and scheme_code
                and units
            ):

                try:
                    units = float(units)

                    nav_data = get_latest_mutual_fund_nav(
                        scheme_code
                    )

                    if nav_data:
                        latest_nav = nav_data['nav']
                        latest_nav_date = nav_data['date']

                        current_value = (
                            units * latest_nav
                        )

                except (ValueError, TypeError):
                    pass

            # --------------------------------------------------
            # GAIN / LOSS
            # --------------------------------------------------

            gain_loss = (
                current_value - amount
            )

            if amount > 0:
                return_percentage = (
                    gain_loss / amount
                ) * 100
            else:
                return_percentage = 0

            data['Amount'] = amount
            data['CurrentValue'] = current_value
            data['LatestNAV'] = latest_nav
            data['LatestNAVDate'] = latest_nav_date
            data['GainLoss'] = gain_loss
            data['ReturnPercentage'] = return_percentage

            total_invested += amount
            total_current_value += current_value

            investments_list.append(data)


    except Exception as e:

        print(
            f"Error loading investments: "
            f"{type(e).__name__}: {e}"
        )

    total_gain_loss = (
        total_current_value - total_invested
    )

    if total_invested > 0:

        total_return_percentage = (
            total_gain_loss /
            total_invested
        ) * 100

    else:

        total_return_percentage = 0
    # -----------------------------
    # Asset Allocation Analysis
    # -----------------------------
    asset_allocation = {}

    for investment in investments_list:
        asset_type = investment.get("AssetType", "Other")
        current_value = float(investment.get("CurrentValue", 0) or 0)

        if asset_type not in asset_allocation:
            asset_allocation[asset_type] = 0

        asset_allocation[asset_type] += current_value

    # Convert values into percentages
    asset_allocation_percentage = {}

    if total_current_value > 0:
        for asset_type, value in asset_allocation.items():
            asset_allocation_percentage[asset_type] = (
                value / total_current_value
            ) * 100


    

    return render_template(
        'investments.html',

        investments=investments_list,

        total_invested=round(
            total_invested,
            2
        ),

        total_current_value=round(
            total_current_value,
            2
        ),

        total_gain_loss=round(
            total_gain_loss,
            2
        ),

        total_return_percentage=round(
            total_return_percentage,
            2
        ),
        asset_allocation=asset_allocation,
        asset_allocation_percentage=asset_allocation_percentage
    )



@app.route('/investments/edit/<investment_id>', methods=['GET', 'POST'])
@login_required
def edit_investment(investment_id):

    if not db:
        return "Firestore is not connected.", 500

    user_id = current_user.get_id()

    investment_ref = (
        db.collection('users')
        .document(user_id)
        .collection('investments')
        .document(investment_id)
    )

    investment_doc = investment_ref.get()

    if not investment_doc.exists:
        flash("Investment not found.", "error")
        return redirect(url_for('investments'))

    investment = investment_doc.to_dict()

    if request.method == 'POST':

        try:
            name = request.form.get('name', '').strip()
            asset_type = request.form.get('asset_type', '').strip()
            amount = float(request.form.get('amount', 0))
            purchase_date = request.form.get('purchase_date', '')
            notes = request.form.get('notes', '').strip()

            # -----------------------------------
            # BASIC VALIDATION
            # -----------------------------------

            if not name:
                flash("Investment name is required.", "error")
                return redirect(
                    url_for(
                        'edit_investment',
                        investment_id=investment_id
                    )
                )

            if not asset_type:
                flash("Asset type is required.", "error")
                return redirect(
                    url_for(
                        'edit_investment',
                        investment_id=investment_id
                    )
                )

            if amount <= 0:
                flash(
                    "Investment amount must be greater than 0.",
                    "error"
                )
                return redirect(
                    url_for(
                        'edit_investment',
                        investment_id=investment_id
                    )
                )

            if not purchase_date:
                flash(
                    "Purchase date is required.",
                    "error"
                )
                return redirect(
                    url_for(
                        'edit_investment',
                        investment_id=investment_id
                    )
                )

            # -----------------------------------
            # MUTUAL FUND
            # -----------------------------------

            if asset_type == 'Mutual Fund':

                scheme_code = request.form.get(
                    'scheme_code',
                    ''
                ).strip()

                if not scheme_code:
                    # Preserve the existing scheme code
                    scheme_code = str(
                        investment.get('SchemeCode', '')
                    ).strip()

                if not scheme_code:
                    flash(
                        "Mutual fund scheme code is required.",
                        "error"
                    )
                    return redirect(
                        url_for(
                            'edit_investment',
                            investment_id=investment_id
                        )
                    )

                # Get purchase-date NAV
                nav_data = get_mutual_fund_nav_on_or_before_date(
                    scheme_code,
                    purchase_date
                )

                if not nav_data:
                    flash(
                        "Unable to find NAV for the selected "
                        "mutual fund and purchase date.",
                        "error"
                    )
                    return redirect(
                        url_for(
                            'edit_investment',
                            investment_id=investment_id
                        )
                    )

                purchase_nav = nav_data['nav']
                purchase_nav_date = nav_data['date']

                units = amount / purchase_nav

                # Current value is calculated dynamically
                # on the investments page.
                current_value = 0

                investment_ref.update({
                    'Name': name,
                    'AssetType': asset_type,
                    'Amount': amount,
                    'CurrentValue': current_value,
                    'PurchaseDate': purchase_date,
                    'Notes': notes,

                    'SchemeCode': scheme_code,
                    'PurchaseNAV': purchase_nav,
                    'PurchaseNAVDate': purchase_nav_date,
                    'Units': units,

                    'UpdatedAt': datetime.now(timezone.utc)
                })

            # -----------------------------------
            # NON-MUTUAL FUND
            # -----------------------------------

            else:

                current_value_raw = request.form.get(
                    'current_value',
                    ''
                ).strip()

                if not current_value_raw:
                    flash(
                        "Current value is required "
                        "for this asset.",
                        "error"
                    )
                    return redirect(
                        url_for(
                            'edit_investment',
                            investment_id=investment_id
                        )
                    )

                current_value = float(current_value_raw)

                if current_value < 0:
                    flash(
                        "Current value cannot be negative.",
                        "error"
                    )
                    return redirect(
                        url_for(
                            'edit_investment',
                            investment_id=investment_id
                        )
                    )

                investment_ref.update({
                    'Name': name,
                    'AssetType': asset_type,
                    'Amount': amount,
                    'CurrentValue': current_value,
                    'PurchaseDate': purchase_date,
                    'Notes': notes,

                    'UpdatedAt': datetime.now(timezone.utc)
                })

            flash(
                "Investment updated successfully.",
                "success"
            )

            return redirect(url_for('investments'))

        except (ValueError, TypeError):

            flash(
                "Please enter valid numerical values.",
                "error"
            )

            return redirect(
                url_for(
                    'edit_investment',
                    investment_id=investment_id
                )
            )

        except Exception as e:

            print(
                f"Error updating investment: "
                f"{type(e).__name__}: {e}"
            )

            flash(
                "Unable to update investment.",
                "error"
            )

            return redirect(url_for('investments'))

    return render_template(
        'edit_investment.html',
        investment=investment,
        investment_id=investment_id
    )

@app.route('/investments/delete/<investment_id>', methods=['POST'])
@login_required
def delete_investment(investment_id):

    if not db:
        return "Firestore is not connected.", 500

    user_id = current_user.get_id()

    investment_ref = (
        db.collection('users')
        .document(user_id)
        .collection('investments')
        .document(investment_id)
    )

    try:
        investment_doc = investment_ref.get()

        if not investment_doc.exists:
            flash("Investment not found.", "error")
            return redirect(url_for('investments'))

        investment_ref.delete()

        flash("Investment deleted successfully.", "success")

    except Exception as e:

        print(
            f"Error deleting investment: "
            f"{type(e).__name__}: {e}"
        )

        flash(
            "Unable to delete investment.",
            "error"
        )

    return redirect(url_for('investments'))



# ==========================================================
# MUTUAL FUND NAV HELPER
# ==========================================================

def get_latest_mutual_fund_nav(scheme_code):
    if not scheme_code:
        return None

    target_scheme = str(scheme_code).strip()

    try:
        url = "https://portal.amfiindia.com/spages/NAVAll.txt"

        response = requests.get(
            url,
            timeout=15,
            headers={"User-Agent": "Mozilla/5.0"}
        )

        if response.status_code != 200:
            print("AMFI returned status:", response.status_code)
            return None

        content = response.content.decode(
            "utf-8",
            errors="replace"
        )

        for line in content.splitlines():

            line = line.strip()

            if not line:
                continue

            line = line.replace("\ufeff", "")

            parts = [p.strip() for p in line.split(";")]

            # Current AMFI format:
            # Scheme Code
            # ISIN
            # ISIN
            # Scheme Name
            # Plan
            # Option
            # NAV
            # Date
            if len(parts) >= 8:

                row_scheme_code = parts[0]

                if row_scheme_code != target_scheme:
                    continue

                try:
                    nav = float(parts[6])
                except (ValueError, TypeError):
                    continue

                nav_date = parts[7]

                if nav > 0:

                    print(
                        f"AMFI NAV found: "
                        f"{target_scheme} -> "
                        f"{nav} ({nav_date})"
                    )

                    return {
                        "nav": nav,
                        "date": nav_date
                    }

            # Old AMFI format fallback
            elif len(parts) >= 6:

                row_scheme_code = parts[0]

                if row_scheme_code != target_scheme:
                    continue

                try:
                    nav = float(parts[4])
                except (ValueError, TypeError):
                    continue

                nav_date = parts[5]

                if nav > 0:

                    print(
                        f"AMFI old-format NAV found: "
                        f"{target_scheme} -> "
                        f"{nav} ({nav_date})"
                    )

                    return {
                        "nav": nav,
                        "date": nav_date
                    }

        print(
            f"Scheme code {target_scheme} "
            f"not found in current AMFI NAV data."
        )

        return None

    except Exception as e:

        print(
            f"AMFI NAV error for {target_scheme}: {e}"
        )

        return None


def get_mutual_fund_nav_on_or_before_date(scheme_code, purchase_date):
    """
    Fetch the NAV applicable to the purchase date.

    If there is no NAV exactly on the purchase date
    (for example, a weekend/market holiday), use the
    most recent available NAV before that date.

    Returns:
        {
            'nav': float,
            'date': str
        }

        or None if no suitable NAV is found.
    """

    if not scheme_code or not purchase_date:
        return None

    try:
        url = f"https://api.mfapi.in/mf/{scheme_code}"

        response = requests.get(
            url,
            timeout=10
        )

        if response.status_code != 200:
            print(
                f"NAV API returned status "
                f"{response.status_code}"
            )
            return None

        data = response.json()

        nav_history = data.get('data', [])

        if not nav_history:
            return None

        # Convert HTML form date:
        # YYYY-MM-DD
        target_date = datetime.strptime(
            purchase_date,
            "%Y-%m-%d"
        ).date()

        # MFAPI returns dates in DD-MM-YYYY format
        for record in nav_history:

            nav_date_string = record.get('date', '')
            nav_value = float(record.get('nav', 0) or 0)

            if not nav_date_string or nav_value <= 0:
                continue

            nav_date = datetime.strptime(
                nav_date_string,
                "%d-%m-%Y"
            ).date()

            # Use exact date or latest NAV before it
            if nav_date <= target_date:

                return {
                    'nav': nav_value,
                    'date': nav_date_string
                }

        return None

    except Exception as e:

        print(
            f"Error fetching NAV for purchase date: {e}"
        )

        return None
    
# ==========================================================
# MUTUAL FUND SEARCH HELPER
# ==========================================================

def search_mutual_funds(query):
    """
    Search Indian mutual fund schemes by name.

    Returns a list of:
        {
            'scheme_code': ...,
            'scheme_name': ...
        }
    """

    if not query:
        return []

    try:

        url = "https://api.mfapi.in/mf/search"

        response = requests.get(
            url,
            params={
                'q': query
            },
            timeout=10
        )

        if response.status_code != 200:
            print(
                f"Fund search API returned "
                f"status {response.status_code}"
            )
            return []

        results = response.json()

        if not isinstance(results, list):
            return []

        funds = []

        for item in results[:20]:

            scheme_code = item.get(
                'schemeCode'
            )

            scheme_name = item.get(
                'schemeName',
                ''
            )

            if scheme_code and scheme_name:

                funds.append({
                    'scheme_code': scheme_code,
                    'scheme_name': scheme_name
                })

        return funds

    except Exception as e:

        print(
            f"Error searching mutual funds: {e}"
        )

        return []

# ==========================================================
# MUTUAL FUND SEARCH API
# ==========================================================

@app.route('/api/mutual-funds/search')
@login_required
def mutual_fund_search_api():

    query = request.args.get(
        'q',
        ''
    ).strip()

    if len(query) < 2:
        return jsonify([])

    results = search_mutual_funds(query)

    return jsonify(results)

from flask import send_from_directory

@app.route("/service-worker.js")
def service_worker():
    return send_from_directory("static", "service-worker.js", mimetype="application/javascript")


@app.route('/api/mobile/login', methods=['POST'])
def mobile_login():
    if not db:
        return jsonify({'error': 'Database connection error.'}), 500
    data = request.get_json() or {}
    user_id = (data.get('user_id') or '').strip()
    password = data.get('password') or ''

    if not user_id or not password:
        return jsonify({'error': 'Both UserID and password are required.'}), 400

    doc = db.collection('users').document(user_id).get()
    if not doc.exists:
        return jsonify({'error': 'Invalid UserID or password.'}), 401

    user_data = doc.to_dict()
    if not check_password_hash(user_data.get('Password', ''), password):
        return jsonify({'error': 'Invalid UserID or password.'}), 401

    return jsonify({
        'user_id': doc.id,
        'email': user_data.get('Email', ''),
        'contact': user_data.get('Contact', '')
    }), 200


@app.route('/api/mobile/register', methods=['POST'])
def mobile_register():
    if not db:
        return jsonify({'error': 'Database connection error.'}), 500
    data = request.get_json() or {}
    user_id = (data.get('user_id') or '').strip()
    password = data.get('password') or ''
    contact = (data.get('contact') or '').strip()
    email = (data.get('email') or '').strip()

    if not all([user_id, password, contact, email]):
        return jsonify({'error': 'All fields are required.'}), 400

    doc_ref = db.collection('users').document(user_id)
    if doc_ref.get().exists:
        return jsonify({'error': 'UserID already taken.'}), 409

    doc_ref.set({
        'UserID': user_id,
        'Password': generate_password_hash(password, method='pbkdf2:sha256'),
        'Contact': contact,
        'Email': email,
        'date_created': datetime.now(timezone.utc)
    })
    return jsonify({'user_id': user_id, 'email': email, 'contact': contact}), 201
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)), debug=False)
