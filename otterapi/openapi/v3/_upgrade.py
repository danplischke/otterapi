"""OpenAPI 3.0 to 3.1 document converter."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from otterapi.openapi.v3.v3 import (
    XML,
    APIKeySecurityScheme,
    Callback,
    Discriminator,
    Encoding,
    Example,
    ExternalDocumentation,
    Header,
    HTTPSecurityScheme,
    Link,
    MediaType,
    OAuth2SecurityScheme,
    OAuthFlows,
    OpenAPI,
    OpenIdConnectSecurityScheme,
    Operation,
    Parameter,
    PathItem,
    Reference,
    RequestBody,
    Response,
    Responses,
    Schema,
    SecurityScheme,
    Server,
    _style_value,
)
from otterapi.openapi.v3_1 import v3_1 as openapi_v3_1
from otterapi.openapi.warnings import WarningCollector

_WARNING_TEMPLATES: dict[str, str] = {
    'nullable_to_type_array': 'Converting nullable field to type array for schema',
    'nullable_without_type': 'Schema has nullable=true without type, converting to type: [null]',
    'exclusive_maximum': 'Converting exclusiveMaximum from boolean to numeric',
    'exclusive_minimum': 'Converting exclusiveMinimum from boolean to numeric',
}


class _V3ToV31Upgrader:
    """Converts an OpenAPI 3.0 :class:`OpenAPI` document to OpenAPI 3.1."""

    def __init__(self, doc: OpenAPI) -> None:
        self.doc = doc

    def upgrade(self) -> tuple[openapi_v3_1.OpenAPI, list[str]]:
        """Upgrade this OpenAPI 3.0 specification to OpenAPI 3.1.

        Returns:
            A tuple of (OpenAPI 3.1 model, list of warnings)

        Key changes in 3.1:
        - nullable property removed, use type arrays instead
        - exclusiveMaximum/exclusiveMinimum changed from boolean to numeric
        - New jsonSchemaDialect field
        - Version updated to 3.1.x

        Warnings are deduplicated and summarized to avoid overwhelming output
        for large APIs.
        """
        warning_collector = WarningCollector(_WARNING_TEMPLATES)

        # Convert basic metadata
        info = self._convert_info_to_3_1()

        # Convert components
        components = (
            self._convert_components_to_3_1(warning_collector)
            if self.doc.components
            else None
        )

        # Convert paths
        paths = (
            self._convert_paths_to_3_1(warning_collector) if self.doc.paths else None
        )

        # Convert servers
        servers = (
            [self._convert_server_to_3_1(s) for s in self.doc.servers]
            if self.doc.servers
            else None
        )

        # Convert security requirements
        security = None
        if self.doc.security:
            security = [
                openapi_v3_1.SecurityRequirement(root=dict(req.root.items()))
                for req in self.doc.security
            ]

        # Convert tags
        tags = None
        if self.doc.tags:
            tags = [
                openapi_v3_1.Tag(
                    name=tag.name,
                    description=tag.description,
                    externalDocs=self._convert_external_docs_to_3_1(tag.externalDocs)
                    if tag.externalDocs
                    else None,
                )
                for tag in self.doc.tags
            ]

        # Convert external docs
        external_docs = (
            self._convert_external_docs_to_3_1(self.doc.externalDocs)
            if self.doc.externalDocs
            else None
        )

        # Build OpenAPI 3.1 object
        openapi_3_1 = openapi_v3_1.OpenAPI(
            openapi='3.1.0',
            info=info,
            jsonSchemaDialect='https://spec.openapis.org/oas/3.1/dialect/base',
            servers=servers,
            paths=paths,
            components=components,
            security=security,
            tags=tags,
            externalDocs=external_docs,
        )

        return openapi_3_1, warning_collector.get_warnings()

    def _convert_info_to_3_1(self) -> openapi_v3_1.Info:
        """Convert Info object from OpenAPI 3.0 to 3.1."""
        contact = None
        if self.doc.info.contact:
            contact = openapi_v3_1.Contact(
                name=self.doc.info.contact.name,
                url=self.doc.info.contact.url,
                email=self.doc.info.contact.email,
            )

        license_obj = None
        if self.doc.info.license:
            license_obj = openapi_v3_1.License(
                name=self.doc.info.license.name, url=self.doc.info.license.url
            )

        return openapi_v3_1.Info(
            title=self.doc.info.title,
            version=self.doc.info.version,
            summary=None,  # New in 3.1, not present in 3.0
            description=self.doc.info.description,
            termsOfService=self.doc.info.termsOfService,
            contact=contact,
            license=license_obj,
        )

    def _convert_server_to_3_1(self, server: Server) -> openapi_v3_1.Server:
        """Convert Server object from OpenAPI 3.0 to 3.1."""
        variables = None
        if server.variables:
            variables = {
                name: openapi_v3_1.ServerVariable(
                    enum=var.enum, default=var.default, description=var.description
                )
                for name, var in server.variables.items()
            }

        return openapi_v3_1.Server(
            url=server.url, description=server.description, variables=variables
        )

    def _convert_external_docs_to_3_1(
        self, docs: ExternalDocumentation
    ) -> openapi_v3_1.ExternalDocumentation:
        """Convert ExternalDocumentation from OpenAPI 3.0 to 3.1."""
        return openapi_v3_1.ExternalDocumentation(
            url=docs.url, description=docs.description
        )

    @staticmethod
    def _convert_component_map(
        items: dict[str, Any] | None,
        converter: Callable[[Any], Any],
    ) -> dict[str, Any] | None:
        """Convert each value in a components sub-map, or None if the map is absent."""
        if not items:
            return None
        return {name: converter(value) for name, value in items.items()}

    def _convert_components_to_3_1(
        self, warnings: WarningCollector
    ) -> openapi_v3_1.Components | None:
        """Convert Components object from OpenAPI 3.0 to 3.1."""
        if not self.doc.components:
            return None

        schemas = self._convert_component_map(
            self.doc.components.schemas,
            lambda schema: self._convert_schema_or_ref_to_3_1(schema, warnings),
        )
        responses = self._convert_component_map(
            self.doc.components.responses,
            lambda response: self._convert_response_or_ref_to_3_1(response, warnings),
        )
        parameters = self._convert_component_map(
            self.doc.components.parameters,
            lambda param: self._convert_parameter_or_ref_to_3_1(param, warnings),
        )
        examples = self._convert_component_map(
            self.doc.components.examples,
            self._convert_example_or_ref_to_3_1,
        )
        request_bodies = self._convert_component_map(
            self.doc.components.requestBodies,
            lambda body: self._convert_request_body_or_ref_to_3_1(body, warnings),
        )
        headers = self._convert_component_map(
            self.doc.components.headers,
            lambda header: self._convert_header_or_ref_to_3_1(header, warnings),
        )
        security_schemes = self._convert_component_map(
            self.doc.components.securitySchemes,
            self._convert_security_scheme_or_ref_to_3_1,
        )
        links = self._convert_component_map(
            self.doc.components.links,
            self._convert_link_or_ref_to_3_1,
        )
        callbacks = self._convert_component_map(
            self.doc.components.callbacks,
            lambda callback: self._convert_callback_or_ref_to_3_1(callback, warnings),
        )

        return openapi_v3_1.Components(
            schemas=schemas,
            responses=responses,
            parameters=parameters,
            examples=examples,
            requestBodies=request_bodies,
            headers=headers,
            securitySchemes=security_schemes,
            links=links,
            callbacks=callbacks,
            pathItems=None,  # New in 3.1, not in 3.0
        )

    def _convert_schema_or_ref_to_3_1(
        self, schema_or_ref: Schema | Reference, warnings: WarningCollector
    ) -> openapi_v3_1.Schema | openapi_v3_1.Reference:
        """Convert a Schema or Reference from OpenAPI 3.0 to 3.1."""
        if isinstance(schema_or_ref, Reference):
            # An empty schema object (``{}``) validates as a ``Reference``
            # because the Reference RootModel permits a dict with no ``$ref``
            # key. An empty schema means "any value", so convert it to an empty
            # 3.1 ``Schema`` rather than emitting a bogus empty ``$ref``.
            if not schema_or_ref.root.get('$ref'):
                return openapi_v3_1.Schema()
            return self._convert_reference_to_3_1(schema_or_ref)
        return self._convert_schema_to_3_1(schema_or_ref, warnings)

    def _convert_reference_to_3_1(self, ref: Reference) -> openapi_v3_1.Reference:
        """Convert a Reference from OpenAPI 3.0 to 3.1."""
        # Extract the $ref value from the RootModel
        ref_value = ref.root.get('$ref', '')
        return openapi_v3_1.Reference(
            **{'$ref': ref_value, 'summary': None, 'description': None}
        )

    def _resolve_schema_type_for_3_1(
        self, schema: Schema, warnings: WarningCollector
    ) -> openapi_v3_1.Type | list[openapi_v3_1.Type] | None:
        """Resolve the 3.1 ``type`` value, folding ``nullable: true`` into a type array."""
        if schema.type:
            type_3_1 = openapi_v3_1.Type(schema.type.value)
            if schema.nullable:
                warnings.add('nullable_to_type_array')
                return [type_3_1, openapi_v3_1.Type.null]
            return type_3_1

        if schema.nullable:
            if not (
                schema.allOf
                or schema.anyOf
                or schema.oneOf
                or schema.properties
                or isinstance(schema.additionalProperties, (Schema, Reference))
                or schema.items
                or schema.enum
            ):
                # A bare ``nullable: true`` already accepts any value; folding it
                # into ``type: [null]`` would narrow it to "null only".
                return None
            # nullable without type - preserve nullable semantics for composition schemas
            warnings.add('nullable_without_type')
            return [openapi_v3_1.Type.null]

        return None

    @staticmethod
    def _resolve_schema_exclusive_bounds_for_3_1(
        schema: Schema, warnings: WarningCollector
    ) -> tuple[Any, Any, Any, Any]:
        """Split 3.0's boolean exclusiveMaximum/Minimum into 3.1's numeric bounds.

        In OpenAPI 3.0, ``exclusiveMaximum``/``exclusiveMinimum`` are booleans
        that modify ``maximum``/``minimum``; in 3.1 they are numeric bounds in
        their own right. Returns ``(maximum, exclusive_maximum, minimum,
        exclusive_minimum)`` for the 3.1 schema.
        """
        exclusive_maximum = None
        if schema.exclusiveMaximum and schema.maximum is not None:
            warnings.add('exclusive_maximum')
            exclusive_maximum = schema.maximum

        exclusive_minimum = None
        if schema.exclusiveMinimum and schema.minimum is not None:
            warnings.add('exclusive_minimum')
            exclusive_minimum = schema.minimum

        maximum = schema.maximum if not schema.exclusiveMaximum else None
        minimum = schema.minimum if not schema.exclusiveMinimum else None

        return maximum, exclusive_maximum, minimum, exclusive_minimum

    def _convert_schema_composition_to_3_1(
        self, schema: Schema, warnings: WarningCollector
    ) -> dict[str, Any]:
        """Convert nested sub-schemas: not/allOf/oneOf/anyOf/items/properties/additionalProperties."""
        not_ = (
            self._convert_schema_or_ref_to_3_1(schema.not_, warnings)
            if schema.not_
            else None
        )
        all_of = (
            [self._convert_schema_or_ref_to_3_1(s, warnings) for s in schema.allOf]
            if schema.allOf
            else None
        )
        one_of = (
            [self._convert_schema_or_ref_to_3_1(s, warnings) for s in schema.oneOf]
            if schema.oneOf
            else None
        )
        any_of = (
            [self._convert_schema_or_ref_to_3_1(s, warnings) for s in schema.anyOf]
            if schema.anyOf
            else None
        )
        items = (
            self._convert_schema_or_ref_to_3_1(schema.items, warnings)
            if schema.items
            else None
        )

        properties = None
        if schema.properties:
            properties = {
                name: self._convert_schema_or_ref_to_3_1(prop, warnings)
                for name, prop in schema.properties.items()
            }

        # bool ('any extra property allowed') or a converted schema.
        additional_properties: Any = None
        if schema.additionalProperties is not None:
            if isinstance(schema.additionalProperties, bool):
                additional_properties = schema.additionalProperties
            else:
                additional_properties = self._convert_schema_or_ref_to_3_1(
                    schema.additionalProperties, warnings
                )

        return {
            'not': not_,
            'allOf': all_of,
            'oneOf': one_of,
            'anyOf': any_of,
            'items': items,
            'properties': properties,
            'additionalProperties': additional_properties,
        }

    @staticmethod
    def _convert_schema_discriminator_to_3_1(
        discriminator: Discriminator | None,
    ) -> openapi_v3_1.Discriminator | None:
        if not discriminator:
            return None
        return openapi_v3_1.Discriminator(
            propertyName=discriminator.propertyName,
            mapping=discriminator.mapping,
        )

    @staticmethod
    def _convert_schema_xml_to_3_1(xml: XML | None) -> openapi_v3_1.XML | None:
        if not xml:
            return None
        return openapi_v3_1.XML(
            name=xml.name,
            namespace=xml.namespace,
            prefix=xml.prefix,
            attribute=xml.attribute,
            wrapped=xml.wrapped,
        )

    def _convert_schema_to_3_1(
        self, schema: Schema, warnings: WarningCollector
    ) -> openapi_v3_1.Schema:
        """Convert a Schema from OpenAPI 3.0 to 3.1."""
        type_value = self._resolve_schema_type_for_3_1(schema, warnings)
        maximum, exclusive_maximum, minimum, exclusive_minimum = (
            self._resolve_schema_exclusive_bounds_for_3_1(schema, warnings)
        )
        composition = self._convert_schema_composition_to_3_1(schema, warnings)
        discriminator = self._convert_schema_discriminator_to_3_1(schema.discriminator)
        xml = self._convert_schema_xml_to_3_1(schema.xml)

        external_docs = (
            self._convert_external_docs_to_3_1(schema.externalDocs)
            if schema.externalDocs
            else None
        )

        # Build schema dict excluding None values for optional fields
        schema_dict = {
            'title': schema.title,
            'multipleOf': schema.multipleOf,
            'maximum': maximum,
            'exclusiveMaximum': exclusive_maximum,
            'minimum': minimum,
            'exclusiveMinimum': exclusive_minimum,
            'maxLength': schema.maxLength,
            'minLength': schema.minLength,
            'pattern': schema.pattern,
            'maxItems': schema.maxItems,
            'minItems': schema.minItems,
            'uniqueItems': schema.uniqueItems,
            'maxProperties': schema.maxProperties,
            'minProperties': schema.minProperties,
            'required': schema.required,
            'enum': schema.enum,
            'type': type_value,
            'prefixItems': None,
            'patternProperties': None,
            'format': schema.format,
            'description': schema.description,
            'default': schema.default,
            'discriminator': discriminator,
            'readOnly': schema.readOnly,
            'writeOnly': schema.writeOnly,
            'example': schema.example,
            'examples': None,
            'externalDocs': external_docs,
            'deprecated': schema.deprecated,
            'xml': xml,
            **composition,
        }

        # Remove None values to avoid extra_forbid issues
        schema_dict = {k: v for k, v in schema_dict.items() if v is not None}

        return openapi_v3_1.Schema.model_validate(schema_dict)

    def _convert_response_or_ref_to_3_1(
        self, response_or_ref: Response | Reference, warnings: WarningCollector
    ) -> openapi_v3_1.Response | openapi_v3_1.Reference:
        """Convert a Response or Reference from OpenAPI 3.0 to 3.1."""
        if isinstance(response_or_ref, Reference):
            return self._convert_reference_to_3_1(response_or_ref)
        return self._convert_response_to_3_1(response_or_ref, warnings)

    def _convert_response_to_3_1(
        self, response: Response, warnings: WarningCollector
    ) -> openapi_v3_1.Response:
        """Convert a Response from OpenAPI 3.0 to 3.1."""
        headers = None
        if response.headers:
            headers = {}
            for name, header in response.headers.items():
                headers[name] = self._convert_header_or_ref_to_3_1(header, warnings)

        content = None
        if response.content:
            content = {}
            for media_type, media_type_obj in response.content.items():
                content[media_type] = self._convert_media_type_to_3_1(
                    media_type_obj, warnings
                )

        links = None
        if response.links:
            links = {}
            for name, link in response.links.items():
                links[name] = self._convert_link_or_ref_to_3_1(link)

        return openapi_v3_1.Response(
            description=response.description,
            headers=headers,
            content=content,
            links=links,
        )

    def _convert_media_type_to_3_1(
        self, media_type: MediaType, warnings: WarningCollector
    ) -> openapi_v3_1.MediaType:
        """Convert a MediaType from OpenAPI 3.0 to 3.1."""
        schema_ = None
        if media_type.schema_:
            schema_ = self._convert_schema_or_ref_to_3_1(media_type.schema_, warnings)

        examples = None
        if media_type.examples:
            examples = {}
            for name, example in media_type.examples.items():
                examples[name] = self._convert_example_or_ref_to_3_1(example)

        encoding = None
        if media_type.encoding:
            encoding = {}
            for name, enc in media_type.encoding.items():
                encoding[name] = self._convert_encoding_to_3_1(enc, warnings)

        media_type_dict = {
            'schema': schema_,
            'example': media_type.example,
            'examples': examples,
            'encoding': encoding,
        }

        # Remove None values
        media_type_dict = {k: v for k, v in media_type_dict.items() if v is not None}

        return openapi_v3_1.MediaType.model_validate(media_type_dict)

    def _convert_encoding_to_3_1(
        self, encoding: Encoding, warnings: WarningCollector
    ) -> openapi_v3_1.Encoding:
        """Convert an Encoding from OpenAPI 3.0 to 3.1."""
        headers = None
        if encoding.headers:
            headers = {}
            for name, header in encoding.headers.items():
                headers[name] = self._convert_header_or_ref_to_3_1(header, warnings)

        return openapi_v3_1.Encoding(
            contentType=encoding.contentType,
            headers=headers,
            style=_style_value(encoding.style),
            explode=encoding.explode,
            allowReserved=encoding.allowReserved,
        )

    def _convert_parameter_or_ref_to_3_1(
        self, param_or_ref: Parameter | Reference, warnings: WarningCollector
    ) -> openapi_v3_1.Parameter | openapi_v3_1.Reference:
        """Convert a Parameter or Reference from OpenAPI 3.0 to 3.1."""
        if isinstance(param_or_ref, Reference):
            return self._convert_reference_to_3_1(param_or_ref)
        return self._convert_parameter_to_3_1(param_or_ref, warnings)

    def _convert_parameter_to_3_1(
        self, param: Parameter, warnings: WarningCollector
    ) -> openapi_v3_1.Parameter:
        """Convert a Parameter from OpenAPI 3.0 to 3.1."""
        schema_ = None
        if param.schema_:
            schema_ = self._convert_schema_or_ref_to_3_1(param.schema_, warnings)

        content = None
        if param.content:
            content = {}
            for media_type, media_type_obj in param.content.items():
                content[media_type] = self._convert_media_type_to_3_1(
                    media_type_obj, warnings
                )

        examples = None
        if param.examples:
            examples = {}
            for name, example in param.examples.items():
                examples[name] = self._convert_example_or_ref_to_3_1(example)

        param_dict = {
            'name': param.name,
            'in': param.in_,
            'description': param.description,
            'required': param.required,
            'deprecated': param.deprecated,
            'allowEmptyValue': param.allowEmptyValue,
            'style': _style_value(param.style),
            'explode': param.explode,
            'allowReserved': param.allowReserved,
            'schema': schema_,
            'content': content,
            'example': param.example,
            'examples': examples,
        }

        # Remove None values
        param_dict = {k: v for k, v in param_dict.items() if v is not None}

        return openapi_v3_1.Parameter.model_validate(param_dict)

    def _convert_header_or_ref_to_3_1(
        self, header_or_ref: Header | Reference, warnings: WarningCollector
    ) -> openapi_v3_1.Header | openapi_v3_1.Reference:
        """Convert a Header or Reference from OpenAPI 3.0 to 3.1."""
        if isinstance(header_or_ref, Reference):
            return self._convert_reference_to_3_1(header_or_ref)
        return self._convert_header_to_3_1(header_or_ref, warnings)

    def _convert_header_to_3_1(
        self, header: Header, warnings: WarningCollector
    ) -> openapi_v3_1.Header:
        """Convert a Header from OpenAPI 3.0 to 3.1."""
        schema_ = None
        if header.schema_:
            schema_ = self._convert_schema_or_ref_to_3_1(header.schema_, warnings)

        content = None
        if header.content:
            content = {}
            for media_type, media_type_obj in header.content.items():
                content[media_type] = self._convert_media_type_to_3_1(
                    media_type_obj, warnings
                )

        examples = None
        if header.examples:
            examples = {}
            for name, example in header.examples.items():
                examples[name] = self._convert_example_or_ref_to_3_1(example)

        header_dict = {
            'description': header.description,
            'required': header.required,
            'deprecated': header.deprecated,
            'allowEmptyValue': header.allowEmptyValue,
            'style': _style_value(header.style),
            'explode': header.explode,
            'allowReserved': header.allowReserved,
            'schema': schema_,
            'content': content,
            'example': header.example,
            'examples': examples,
        }

        # Remove None values
        header_dict = {k: v for k, v in header_dict.items() if v is not None}

        return openapi_v3_1.Header.model_validate(header_dict)

    def _convert_example_or_ref_to_3_1(
        self, example: Example | Reference
    ) -> openapi_v3_1.Example | openapi_v3_1.Reference:
        """Convert an Example or Reference from OpenAPI 3.0 to 3.1."""
        if isinstance(example, Reference):
            return self._convert_reference_to_3_1(example)
        return openapi_v3_1.Example(
            summary=example.summary,
            description=example.description,
            value=example.value,
            externalValue=example.externalValue,
        )

    def _convert_request_body_or_ref_to_3_1(
        self, body_or_ref: RequestBody | Reference, warnings: WarningCollector
    ) -> openapi_v3_1.RequestBody | openapi_v3_1.Reference:
        """Convert a RequestBody or Reference from OpenAPI 3.0 to 3.1."""
        if isinstance(body_or_ref, Reference):
            return self._convert_reference_to_3_1(body_or_ref)

        content = {}
        for media_type, media_type_obj in body_or_ref.content.items():
            content[media_type] = self._convert_media_type_to_3_1(
                media_type_obj, warnings
            )

        return openapi_v3_1.RequestBody(
            description=body_or_ref.description,
            content=content,
            required=body_or_ref.required,
        )

    def _convert_link_or_ref_to_3_1(
        self, link: Link | Reference
    ) -> openapi_v3_1.Link | openapi_v3_1.Reference:
        """Convert a Link or Reference from OpenAPI 3.0 to 3.1."""
        if isinstance(link, Reference):
            return self._convert_reference_to_3_1(link)

        server = self._convert_server_to_3_1(link.server) if link.server else None

        return openapi_v3_1.Link(
            operationId=link.operationId,
            operationRef=link.operationRef,
            parameters=link.parameters,
            requestBody=link.requestBody,
            description=link.description,
            server=server,
        )

    @staticmethod
    def _build_api_key_security_scheme_3_1(
        sec_scheme: APIKeySecurityScheme,
    ) -> openapi_v3_1.SecurityScheme:
        inner = openapi_v3_1.APIKeySecurityScheme.model_validate(
            {
                'type': openapi_v3_1.SecuritySchemeType.apiKey,
                'name': sec_scheme.name,
                'in': sec_scheme.in_.value,
                'description': sec_scheme.description,
            }
        )
        return openapi_v3_1.SecurityScheme(root=inner)

    @staticmethod
    def _build_http_security_scheme_3_1(
        sec_scheme: HTTPSecurityScheme,
    ) -> openapi_v3_1.SecurityScheme:
        return openapi_v3_1.SecurityScheme(
            root=openapi_v3_1.HTTPSecurityScheme(
                type=openapi_v3_1.SecuritySchemeType.http,
                scheme=sec_scheme.scheme,
                bearerFormat=sec_scheme.bearerFormat,
                description=sec_scheme.description,
            )
        )

    @staticmethod
    def _build_oauth_flows_3_1(flows: OAuthFlows) -> openapi_v3_1.OAuthFlows:
        """Convert each declared OAuth2 flow (implicit/password/clientCredentials/authorizationCode)."""
        return openapi_v3_1.OAuthFlows(
            implicit=openapi_v3_1.ImplicitOAuthFlow(
                authorizationUrl=flows.implicit.authorizationUrl,
                refreshUrl=flows.implicit.refreshUrl,
                scopes=flows.implicit.scopes,
            )
            if flows.implicit
            else None,
            password=openapi_v3_1.PasswordOAuthFlow(
                tokenUrl=flows.password.tokenUrl,
                refreshUrl=flows.password.refreshUrl,
                scopes=flows.password.scopes,
            )
            if flows.password
            else None,
            clientCredentials=openapi_v3_1.ClientCredentialsFlow(
                tokenUrl=flows.clientCredentials.tokenUrl,
                refreshUrl=flows.clientCredentials.refreshUrl,
                scopes=flows.clientCredentials.scopes,
            )
            if flows.clientCredentials
            else None,
            authorizationCode=openapi_v3_1.AuthorizationCodeOAuthFlow(
                authorizationUrl=flows.authorizationCode.authorizationUrl,
                tokenUrl=flows.authorizationCode.tokenUrl,
                refreshUrl=flows.authorizationCode.refreshUrl,
                scopes=flows.authorizationCode.scopes,
            )
            if flows.authorizationCode
            else None,
        )

    def _build_oauth2_security_scheme_3_1(
        self, sec_scheme: OAuth2SecurityScheme
    ) -> openapi_v3_1.SecurityScheme:
        inner = openapi_v3_1.OAuth2SecurityScheme(
            type=openapi_v3_1.SecuritySchemeType.oauth2,
            flows=self._build_oauth_flows_3_1(sec_scheme.flows),
            description=sec_scheme.description,
        )
        return openapi_v3_1.SecurityScheme(root=inner)

    @staticmethod
    def _build_openid_connect_security_scheme_3_1(
        sec_scheme: OpenIdConnectSecurityScheme,
    ) -> openapi_v3_1.SecurityScheme:
        inner = openapi_v3_1.OpenIdConnectSecurityScheme(
            type=openapi_v3_1.SecuritySchemeType.openIdConnect,
            openIdConnectUrl=sec_scheme.openIdConnectUrl,
            description=sec_scheme.description,
        )
        return openapi_v3_1.SecurityScheme(root=inner)

    def _convert_security_scheme_or_ref_to_3_1(
        self, scheme: SecurityScheme | Reference
    ) -> openapi_v3_1.SecurityScheme | openapi_v3_1.Reference:
        """Convert a SecurityScheme or Reference from OpenAPI 3.0 to 3.1."""
        if isinstance(scheme, Reference):
            return self._convert_reference_to_3_1(scheme)

        # SecurityScheme is a RootModel with Union, need to access root
        sec_scheme = scheme.root

        if isinstance(sec_scheme, APIKeySecurityScheme):
            return self._build_api_key_security_scheme_3_1(sec_scheme)
        if isinstance(sec_scheme, HTTPSecurityScheme):
            return self._build_http_security_scheme_3_1(sec_scheme)
        if isinstance(sec_scheme, OAuth2SecurityScheme):
            return self._build_oauth2_security_scheme_3_1(sec_scheme)
        if isinstance(sec_scheme, OpenIdConnectSecurityScheme):
            return self._build_openid_connect_security_scheme_3_1(sec_scheme)

        raise ValueError(f'Unknown security scheme type: {type(sec_scheme)}')

    def _convert_callback_or_ref_to_3_1(
        self, callback_or_ref: Callback | Reference, warnings: WarningCollector
    ) -> openapi_v3_1.Callback | openapi_v3_1.Reference:
        """Convert a Callback or Reference from OpenAPI 3.0 to 3.1."""
        if isinstance(callback_or_ref, Reference):
            return self._convert_reference_to_3_1(callback_or_ref)

        converted: dict[str, openapi_v3_1.PathItem | openapi_v3_1.Reference] = {}
        for expr, item_or_ref in callback_or_ref.root.items():
            if isinstance(item_or_ref, Reference):
                converted[expr] = self._convert_reference_to_3_1(item_or_ref)
            else:
                converted[expr] = self._convert_path_item_to_3_1(item_or_ref, warnings)
        return openapi_v3_1.Callback(root=converted)

    def _convert_paths_to_3_1(
        self, warnings: WarningCollector
    ) -> openapi_v3_1.Paths | None:
        """Convert Paths from OpenAPI 3.0 to 3.1."""
        if not self.doc.paths:
            return None

        # Paths is a RootModel containing a dict. Typed loosely because
        # vendor-extension keys pass through as 3.0 objects while real
        # paths are converted to their 3.1 equivalents.
        paths_dict: dict[str, Any] = {}

        for path, path_item in self.doc.paths.root.items():
            if path.startswith('x-'):
                # Vendor extension, pass through
                paths_dict[path] = path_item
            else:
                # Convert PathItem
                paths_dict[path] = self._convert_path_item_to_3_1(path_item, warnings)

        return openapi_v3_1.Paths(root=paths_dict)

    def _convert_path_item_to_3_1(
        self, path_item: PathItem, warnings: WarningCollector
    ) -> openapi_v3_1.PathItem:
        """Convert a PathItem from OpenAPI 3.0 to 3.1."""
        parameters = None
        if path_item.parameters:
            parameters = [
                self._convert_parameter_or_ref_to_3_1(p, warnings)
                for p in path_item.parameters
            ]

        servers = None
        if path_item.servers:
            servers = [self._convert_server_to_3_1(s) for s in path_item.servers]

        # Convert operations
        get = (
            self._convert_operation_to_3_1(path_item.get, warnings)
            if path_item.get
            else None
        )
        put = (
            self._convert_operation_to_3_1(path_item.put, warnings)
            if path_item.put
            else None
        )
        post = (
            self._convert_operation_to_3_1(path_item.post, warnings)
            if path_item.post
            else None
        )
        delete = (
            self._convert_operation_to_3_1(path_item.delete, warnings)
            if path_item.delete
            else None
        )
        options = (
            self._convert_operation_to_3_1(path_item.options, warnings)
            if path_item.options
            else None
        )
        head = (
            self._convert_operation_to_3_1(path_item.head, warnings)
            if path_item.head
            else None
        )
        patch = (
            self._convert_operation_to_3_1(path_item.patch, warnings)
            if path_item.patch
            else None
        )
        trace = (
            self._convert_operation_to_3_1(path_item.trace, warnings)
            if path_item.trace
            else None
        )

        path_item_dict = {
            '$ref': path_item.field_ref,
            'summary': path_item.summary,
            'description': path_item.description,
            'get': get,
            'put': put,
            'post': post,
            'delete': delete,
            'options': options,
            'head': head,
            'patch': patch,
            'trace': trace,
            'servers': servers,
            'parameters': parameters,
        }

        # Remove None values
        path_item_dict = {k: v for k, v in path_item_dict.items() if v is not None}

        return openapi_v3_1.PathItem.model_validate(path_item_dict)

    def _convert_operation_to_3_1(
        self, operation: Operation, warnings: WarningCollector
    ) -> openapi_v3_1.Operation:
        """Convert an Operation from OpenAPI 3.0 to 3.1."""
        external_docs = (
            self._convert_external_docs_to_3_1(operation.externalDocs)
            if operation.externalDocs
            else None
        )

        parameters = None
        if operation.parameters:
            parameters = [
                self._convert_parameter_or_ref_to_3_1(p, warnings)
                for p in operation.parameters
            ]

        request_body = None
        if operation.requestBody:
            request_body = self._convert_request_body_or_ref_to_3_1(
                operation.requestBody, warnings
            )

        responses = (
            self._convert_responses_to_3_1(operation.responses, warnings)
            if operation.responses
            else None
        )

        callbacks = None
        if operation.callbacks:
            callbacks = {}
            for name, callback in operation.callbacks.items():
                callbacks[name] = self._convert_callback_or_ref_to_3_1(
                    callback, warnings
                )

        security = None
        if operation.security:
            security = [
                openapi_v3_1.SecurityRequirement(root=dict(req.root.items()))
                for req in operation.security
            ]

        servers = None
        if operation.servers:
            servers = [self._convert_server_to_3_1(s) for s in operation.servers]

        return openapi_v3_1.Operation(
            tags=operation.tags,
            summary=operation.summary,
            description=operation.description,
            externalDocs=external_docs,
            operationId=operation.operationId,
            parameters=parameters,
            requestBody=request_body,
            responses=responses,
            callbacks=callbacks,
            deprecated=operation.deprecated,
            security=security,
            servers=servers,
        )

    def _convert_responses_to_3_1(
        self, responses: Responses, warnings: WarningCollector
    ) -> openapi_v3_1.Responses:
        """Convert Responses from OpenAPI 3.0 to 3.1."""
        converted_responses = {}
        for status_code, response in responses.root.items():
            converted_responses[status_code] = self._convert_response_or_ref_to_3_1(
                response, warnings
            )
        return openapi_v3_1.Responses(root=converted_responses)


def upgrade_v3_to_v3_1(doc: OpenAPI) -> tuple[openapi_v3_1.OpenAPI, list[str]]:
    """Upgrade an OpenAPI 3.0 document to OpenAPI 3.1."""
    return _V3ToV31Upgrader(doc).upgrade()
