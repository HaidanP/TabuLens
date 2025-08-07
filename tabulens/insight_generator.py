"""
Natural language insight generator for TabuLens.
Converts SHAP and LIME explanations into human-readable insights.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
import re


class InsightGenerator:
    """
    Generates natural language insights from ML model explanations.
    """
    
    def __init__(self, task_type: str, target_column: str):
        """
        Initialize the insight generator.
        
        Args:
            task_type: 'classification' or 'regression'
            target_column: Name of the target variable
        """
        self.task_type = task_type
        self.target_column = target_column
        self.insights = []
        
        # Define templates for different insight types
        self._initialize_templates()
    
    def _initialize_templates(self):
        """
        Initialize templates for generating natural language insights.
        """
        self.templates = {
            'primary_driver': {
                'classification': "{feature} is the strongest predictor of {target}, contributing {percentage:.1f}% to the prediction confidence.",
                'regression': "{feature} is the primary driver of {target}, accounting for {percentage:.1f}% of the prediction variance."
            },
            'secondary_factors': {
                'classification': "{features} also show significant influence on {target} classification, with contributions of {percentages} respectively.",
                'regression': "{features} are secondary factors affecting {target}, contributing {percentages} to the prediction."
            },
            'positive_influence': {
                'classification': "{feature} positively influences the likelihood of {target_class}.",
                'regression': "{feature} has a positive relationship with {target}, increasing predicted values."
            },
            'negative_influence': {
                'classification': "{feature} negatively impacts the probability of {target_class}.",
                'regression': "{feature} shows a negative correlation with {target}, reducing predicted values."
            },
            'model_confidence': {
                'classification': "The model shows {confidence_level} confidence in its {target} predictions.",
                'regression': "The model explains {r2_percentage:.1f}% of the variance in {target}."
            },
            'feature_interaction': {
                'general': "There appears to be interaction effects between {feature1} and {feature2} in predicting {target}."
            },
            'outlier_impact': {
                'general': "Extreme values in {feature} may significantly impact {target} predictions."
            }
        }
    
    def generate_comprehensive_insights(self, 
                                      feature_importance: Dict[str, float],
                                      model_metrics: Dict[str, float],
                                      local_explanations: Optional[List[Dict]] = None,
                                      comparison_data: Optional[Dict] = None) -> str:
        """
        Generate comprehensive natural language insights.
        
        Args:
            feature_importance: Dictionary of feature importance scores
            model_metrics: Model performance metrics
            local_explanations: Optional local LIME/SHAP explanations
            comparison_data: Optional SHAP vs LIME comparison data
            
        Returns:
            Comprehensive insight text
        """
        insights = []
        
        # 1. Primary driver insight
        primary_insight = self._generate_primary_driver_insight(feature_importance)
        if primary_insight:
            insights.append(primary_insight)
        
        # 2. Secondary factors insight
        secondary_insight = self._generate_secondary_factors_insight(feature_importance)
        if secondary_insight:
            insights.append(secondary_insight)
        
        # 3. Model performance insight
        performance_insight = self._generate_performance_insight(model_metrics)
        if performance_insight:
            insights.append(performance_insight)
        
        # 4. Feature direction insights
        direction_insights = self._generate_direction_insights(feature_importance, local_explanations)
        insights.extend(direction_insights)
        
        # 5. Stability insight (if comparison data available)
        if comparison_data:
            stability_insight = self._generate_stability_insight(comparison_data)
            if stability_insight:
                insights.append(stability_insight)
        
        # 6. Actionable insights
        actionable_insights = self._generate_actionable_insights(feature_importance)
        insights.extend(actionable_insights)
        
        # Combine all insights
        comprehensive_insight = self._combine_insights(insights)
        
        return comprehensive_insight
    
    def _generate_primary_driver_insight(self, feature_importance: Dict[str, float]) -> str:
        """
        Generate insight about the primary feature driver.
        """
        if not feature_importance:
            return ""
        
        # Get the top feature
        top_feature = list(feature_importance.keys())[0]
        top_importance = list(feature_importance.values())[0]
        
        # Calculate percentage contribution
        total_importance = sum(abs(v) for v in feature_importance.values())
        percentage = (abs(top_importance) / total_importance) * 100
        
        # Clean feature name
        clean_feature = self._clean_feature_name(top_feature)
        clean_target = self._clean_feature_name(self.target_column)
        
        template = self.templates['primary_driver'][self.task_type]
        
        return template.format(
            feature=clean_feature,
            target=clean_target,
            percentage=percentage
        )
    
    def _generate_secondary_factors_insight(self, feature_importance: Dict[str, float]) -> str:
        """
        Generate insight about secondary important features.
        """
        if len(feature_importance) < 2:
            return ""
        
        # Get top 2-4 secondary features
        features = list(feature_importance.keys())[1:4]
        importances = list(feature_importance.values())[1:4]
        
        if not features:
            return ""
        
        # Calculate percentages
        total_importance = sum(abs(v) for v in feature_importance.values())
        percentages = [(abs(imp) / total_importance) * 100 for imp in importances]
        
        # Clean names
        clean_features = [self._clean_feature_name(f) for f in features]
        clean_target = self._clean_feature_name(self.target_column)
        
        # Format feature list and percentages
        if len(clean_features) == 1:
            feature_text = clean_features[0]
            percentage_text = f"{percentages[0]:.1f}%"
        else:
            feature_text = ", ".join(clean_features[:-1]) + f" and {clean_features[-1]}"
            percentage_text = ", ".join([f"{p:.1f}%" for p in percentages[:-1]]) + f" and {percentages[-1]:.1f}%"
        
        template = self.templates['secondary_factors'][self.task_type]
        
        return template.format(
            features=feature_text,
            target=clean_target,
            percentages=percentage_text
        )
    
    def _generate_performance_insight(self, model_metrics: Dict[str, float]) -> str:
        """
        Generate insight about model performance.
        """
        template = self.templates['model_confidence'][self.task_type]
        clean_target = self._clean_feature_name(self.target_column)
        
        if self.task_type == 'classification':
            # Use accuracy for classification
            accuracy = model_metrics.get('accuracy', 0)
            if accuracy >= 0.9:
                confidence_level = "high"
            elif accuracy >= 0.7:
                confidence_level = "moderate"
            else:
                confidence_level = "low"
            
            return template.format(
                confidence_level=confidence_level,
                target=clean_target
            )
        else:
            # Use R² for regression
            r2_score = model_metrics.get('r2_score', 0)
            r2_percentage = max(0, r2_score * 100)  # Ensure non-negative
            
            return template.format(
                r2_percentage=r2_percentage,
                target=clean_target
            )
    
    def _generate_direction_insights(self, 
                                   feature_importance: Dict[str, float],
                                   local_explanations: Optional[List[Dict]] = None) -> List[str]:
        """
        Generate insights about feature direction (positive/negative influence).
        """
        insights = []
        
        if not local_explanations:
            return insights
        
        # Analyze direction from local explanations
        feature_directions = {}
        
        for explanation_data in local_explanations:
            if 'explanation' in explanation_data and 'explanation' in explanation_data['explanation']:
                for feature, importance in explanation_data['explanation']['explanation'].items():
                    if feature not in feature_directions:
                        feature_directions[feature] = []
                    feature_directions[feature].append(importance)
        
        # Determine consistent directions
        for feature, values in feature_directions.items():
            if len(values) < 2:
                continue
            
            avg_value = np.mean(values)
            consistency = np.std(values) / (abs(avg_value) + 1e-6)  # Avoid division by zero
            
            # Only generate insights for features with consistent direction
            if consistency < 1.0 and abs(avg_value) > 0.01:
                clean_feature = self._clean_feature_name(feature)
                clean_target = self._clean_feature_name(self.target_column)
                
                if avg_value > 0:
                    template = self.templates['positive_influence'][self.task_type]
                    insight = template.format(
                        feature=clean_feature,
                        target=clean_target,
                        target_class=clean_target
                    )
                else:
                    template = self.templates['negative_influence'][self.task_type]
                    insight = template.format(
                        feature=clean_feature,
                        target=clean_target,
                        target_class=clean_target
                    )
                
                insights.append(insight)
        
        return insights[:2]  # Limit to top 2 direction insights
    
    def _generate_stability_insight(self, comparison_data: Dict[str, Any]) -> str:
        """
        Generate insight about explanation stability between SHAP and LIME.
        """
        correlation = comparison_data.get('correlation', 0)
        
        if correlation >= 0.7:
            stability_text = "The feature importance rankings are highly consistent across different explanation methods, indicating robust insights."
        elif correlation >= 0.4:
            stability_text = "The feature importance shows moderate consistency across explanation methods."
        else:
            stability_text = "Feature importance rankings vary between explanation methods, suggesting complex feature interactions."
        
        return stability_text
    
    def _generate_actionable_insights(self, feature_importance: Dict[str, float]) -> List[str]:
        """
        Generate actionable insights based on feature importance.
        """
        insights = []
        
        if not feature_importance:
            return insights
        
        # Get top features for actionable recommendations
        top_features = list(feature_importance.keys())[:3]
        clean_target = self._clean_feature_name(self.target_column)
        
        for feature in top_features:
            clean_feature = self._clean_feature_name(feature)
            
            # Generate context-aware actionable insights
            if 'income' in feature.lower() or 'salary' in feature.lower() or 'wage' in feature.lower():
                insights.append(f"To improve {clean_target} outcomes, focus on {clean_feature} optimization.")
            elif 'age' in feature.lower() or 'experience' in feature.lower():
                insights.append(f"{clean_feature} plays a significant role in {clean_target} determination.")
            elif 'score' in feature.lower() or 'rating' in feature.lower():
                insights.append(f"Improving {clean_feature} could positively impact {clean_target}.")
            elif 'education' in feature.lower() or 'degree' in feature.lower():
                insights.append(f"{clean_feature} is a key factor in {clean_target} prediction.")
        
        return insights[:2]  # Limit to top 2 actionable insights
    
    def _clean_feature_name(self, feature_name: str) -> str:
        """
        Clean and format feature names for natural language.
        """
        # Remove underscores and make more readable
        clean_name = feature_name.replace('_', ' ')
        
        # Handle common abbreviations
        abbreviations = {
            'amt': 'amount',
            'num': 'number',
            'avg': 'average',
            'max': 'maximum',
            'min': 'minimum',
            'std': 'standard deviation',
            'pct': 'percentage'
        }
        
        for abbr, full in abbreviations.items():
            clean_name = re.sub(rf'\\b{abbr}\\b', full, clean_name, flags=re.IGNORECASE)
        
        # Capitalize first letter
        clean_name = clean_name.strip().capitalize()
        
        return clean_name
    
    def _combine_insights(self, insights: List[str]) -> str:
        """
        Combine individual insights into a coherent narrative.
        """
        if not insights:
            return "No significant insights could be generated from the model analysis."
        
        # Create a flowing narrative
        combined = f"**Model Analysis Summary:**\n\n"
        
        for i, insight in enumerate(insights):
            if i == 0:
                combined += f"{insight}\n\n"
            elif i == len(insights) - 1:
                combined += f"Finally, {insight.lower()}\n\n"
            else:
                combined += f"Additionally, {insight.lower()}\n\n"
        
        # Add conclusion
        combined += f"**Key Takeaway:** These insights provide a comprehensive understanding of the factors driving {self._clean_feature_name(self.target_column)} predictions in your dataset."
        
        return combined
    
    def generate_quick_insights(self, feature_importance: Dict[str, float], top_n: int = 3) -> str:
        """
        Generate quick, bullet-point insights.
        
        Args:
            feature_importance: Feature importance dictionary
            top_n: Number of top features to include
            
        Returns:
            Quick insights string
        """
        if not feature_importance:
            return "No feature importance data available."
        
        insights = []
        clean_target = self._clean_feature_name(self.target_column)
        
        # Calculate total importance for percentages
        total_importance = sum(abs(v) for v in feature_importance.values())
        
        # Get top N features
        top_features = list(feature_importance.items())[:top_n]
        
        for i, (feature, importance) in enumerate(top_features):
            clean_feature = self._clean_feature_name(feature)
            percentage = (abs(importance) / total_importance) * 100
            
            if i == 0:
                insights.append(f"• **{clean_feature}** is the top predictor ({percentage:.1f}% importance)")
            else:
                insights.append(f"• **{clean_feature}** contributes {percentage:.1f}% to predictions")
        
        return f"**Quick Insights for {clean_target}:**\n\n" + "\n".join(insights)
    
    def generate_comparison_insights(self, comparison_data: Dict[str, Any]) -> str:
        """
        Generate insights comparing SHAP and LIME explanations.
        
        Args:
            comparison_data: Comparison data from ExplainerComparison
            
        Returns:
            Comparison insights string
        """
        correlation = comparison_data.get('correlation', 0)
        shap_top = comparison_data.get('shap_top_features', [])[:5]
        lime_top = comparison_data.get('lime_top_features', [])[:5]
        
        insights = [f"**Explanation Method Comparison:**\n"]
        
        # Correlation insight
        if correlation >= 0.8:
            insights.append(f"• High agreement between SHAP and LIME (correlation: {correlation:.2f})")
            insights.append("• Feature importance rankings are very consistent")
        elif correlation >= 0.5:
            insights.append(f"• Moderate agreement between SHAP and LIME (correlation: {correlation:.2f})")
            insights.append("• Most important features are identified by both methods")
        else:
            insights.append(f"• Low agreement between SHAP and LIME (correlation: {correlation:.2f})")
            insights.append("• Different methods highlight different aspects of the model")
        
        # Top features comparison
        common_features = set(shap_top) & set(lime_top)
        if common_features:
            clean_common = [self._clean_feature_name(f) for f in common_features]
            insights.append(f"• Both methods agree on: {', '.join(clean_common[:3])}")
        
        return "\n".join(insights)
    
    def export_insights_to_dict(self, insights_text: str) -> Dict[str, Any]:
        """
        Export insights to a structured dictionary format.
        
        Args:
            insights_text: Generated insights text
            
        Returns:
            Structured insights dictionary
        """
        return {
            'task_type': self.task_type,
            'target_column': self.target_column,
            'insights_text': insights_text,
            'generated_at': pd.Timestamp.now().isoformat(),
            'insights_length': len(insights_text),
            'structured_sections': {
                'has_primary_driver': 'primary driver' in insights_text.lower(),
                'has_performance_metrics': 'confidence' in insights_text.lower() or 'variance' in insights_text.lower(),
                'has_actionable_items': 'improve' in insights_text.lower() or 'focus' in insights_text.lower()
            }
        }